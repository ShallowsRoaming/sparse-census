"""Evaluate both archived paths against the same complete training moments."""
import csv
import json

import numpy as np

from extract_observations import DATA, INPUTS, STRATA, core, file_hash, frozen_inputs


METHODS = {'C':'C_ruleM_full', 'D':'D_ruleM_diag'}
KEY_LENGTHS = (8,16,24,32,48,64,96)
HIST_LENGTHS = (16,32,64)
QUANTILES = (1,5,10,25,50,75,90,95,99)
# Zero is exactly a bin edge; the exact atom at zero is also tabulated.
HIST_EDGES = np.arange(-60,61,dtype=np.float64)/60


def csv_rows(name, rows):
    with (DATA/name).open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cantelli(mean, variance):
    risk = np.ones_like(mean,dtype=np.float64)
    np.divide(variance,variance+mean**2,out=risk,where=mean>0)
    return risk


def main():
    _, freeze, mining, paths = frozen_inputs()
    obs_path = DATA/'training_margin_observations.npz'
    obs_audit = json.loads((DATA/'observation_audit.json').read_text(encoding='utf-8'))
    assert file_hash(obs_path) == obs_audit['observations_sha256']
    assert obs_audit['freeze_sha256'] == freeze['freeze_sha256']
    n_local = len(core.LOCAL_SHIFTS)
    lam = mining['lambda']
    assert lam == freeze['lambda']
    w_local = core.LOCAL_WEIGHTS
    w_distant = np.full(len(core.BINS),1/len(core.BINS))
    w_joint = np.r_[(1-lam)*w_local,lam*w_distant]
    csv_rows('stratum_weights.csv',[
        dict(stratum=key,competition='Local' if g<n_local else 'Distant',
             observations=obs_audit['counts'][g],within_group_weight=w,objective_weight=j)
        for g,(key,w,j) in enumerate(zip(STRATA,np.r_[w_local,w_distant],w_joint))
    ])
    csv_rows('candidate_path_order.csv',[
        dict(K=k,**{method:paths[key][k-1] for method,key in METHODS.items()})
        for k in range(1,137)
    ])
    rows, increments, summaries, hist_rows = [], [], [], []
    lengths = np.arange(1,137)
    norm = 81*lengths
    full_results = {}
    with np.load(INPUTS/'training_moments.npz',allow_pickle=False) as archive, np.load(obs_path,allow_pickle=False) as obs:
        mu = np.concatenate([archive['local_mu'],archive['hard_mu']])
        cov = np.concatenate([archive['local_cov'],archive['hard_cov']])
        assert tuple(obs['strata']) == STRATA
        for method, key in METHODS.items():
            order = np.asarray(paths[key],dtype=np.int32)
            np.testing.assert_array_equal(np.sort(order),lengths-1)
            per_stratum_score, fail_rates, tie_rates, densities = [], [], [], []
            for g, stratum in enumerate(STRATA):
                z = obs[f'margin_{g}']
                assert len(z) == obs_audit['counts'][g]
                # Reorder both axes by the path and increment the full quadratic form.
                covariance = cov[g][np.ix_(order,order)]
                a = mu[g,order]
                diag = covariance.diagonal()
                cross = 2*np.tril(covariance,k=-1).sum(axis=1)
                b = diag+cross
                m, v = a.cumsum(), b.cumsum()
                vdiag, vcross = diag.cumsum(), cross.cumsum()
                np.testing.assert_allclose(v,vdiag+vcross,rtol=1e-12,atol=1e-10)
                for k in (*KEY_LENGTHS,136):
                    np.testing.assert_allclose(v[k-1],covariance[:k,:k].sum(),rtol=1e-12,atol=1e-10)
                m_norm, v_norm = m/norm, v/norm**2
                score = cantelli(m,v)
                np.testing.assert_allclose(score,cantelli(m_norm,v_norm),rtol=0,atol=1e-12)
                per_stratum_score.append(score)

                raw = np.cumsum(z[:,order],axis=1,dtype=np.int32)
                empirical_m, empirical_v = raw.mean(axis=0),raw.var(axis=0)
                np.testing.assert_allclose(empirical_m,m,rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(empirical_v,v,rtol=1e-11,atol=1e-8)
                failure, tie = (raw<=0).mean(axis=0),(raw==0).mean(axis=0)
                fail_rates.append(failure)
                tie_rates.append(tie)
                assert np.all(failure<=score+1e-12)
                quantiles = np.percentile(raw,QUANTILES,axis=0)/norm
                for j,k in enumerate(lengths):
                    rows.append(dict(method=method,stratum=stratum,K=k,observations=len(z),candidate_index=order[j],
                        expected_margin=m[j],diagonal_variance=vdiag[j],cross_covariance=vcross[j],variance=v[j],
                        normalized_expected_margin=m_norm[j],normalized_diagonal_variance=vdiag[j]/norm[j]**2,
                        normalized_cross_covariance=vcross[j]/norm[j]**2,normalized_variance=v_norm[j],
                        empirical_normalized_mean=empirical_m[j]/norm[j],empirical_normalized_variance=empirical_v[j]/norm[j]**2,
                        empirical_normalized_sd=np.sqrt(empirical_v[j])/norm[j],
                        normalized_min=raw[:,j].min()/norm[j],normalized_max=raw[:,j].max()/norm[j],
                        nonpositive_fraction=failure[j],zero_fraction=tie[j],cantelli_score=score[j],
                        **{f'margin_p{q:02d}':float(quantiles[i,j]) for i,q in enumerate(QUANTILES)}))
                group_histograms = []
                for k in HIST_LENGTHS:
                    counts,_ = np.histogram(raw[:,k-1]/norm[k-1],bins=HIST_EDGES)
                    assert counts.sum() == len(z)
                    density = counts/(len(z)*np.diff(HIST_EDGES))
                    group_histograms.append(density)
                    hist_rows.extend(dict(method=method,stratum=stratum,K=k,left=left,right=right,density=y)
                                     for left,right,y in zip(HIST_EDGES[:-1],HIST_EDGES[1:],density))
                densities.append(group_histograms)

                m0, v0, r0 = np.r_[0,m[:-1]],np.r_[0,v[:-1]],np.r_[1,score[:-1]]
                criterion = m0*m0*b-v0*(2*m0*a+a*a)
                has_positive_means = (m0>0)&(m>0)
                predicted_delta = np.full(len(lengths),np.nan)
                np.divide(criterion,(v0+m0*m0)*(v+m*m),out=predicted_delta,where=has_positive_means)
                actual_delta = score-r0
                np.testing.assert_allclose(predicted_delta[has_positive_means],
                                           actual_delta[has_positive_means],rtol=0,atol=1e-12)
                sign = lambda value: np.sign(value) if abs(value)>1e-12 else 0
                for j,k in enumerate(lengths):
                    eligible = has_positive_means[j]
                    if eligible:
                        assert sign(predicted_delta[j]) == sign(actual_delta[j])
                    increments.append(dict(method=method,stratum=stratum,K_after=k,candidate_index=order[j],
                        m_before=m0[j],v_before=v0[j],added_mean=a[j],added_variance=diag[j],
                        added_cross_covariance=cross[j],added_total_variance=b[j],
                        cantelli_before=r0[j],cantelli_after=score[j],cantelli_change=actual_delta[j],
                        positive_means_before_and_after=bool(eligible),
                        eq23_expression=criterion[j] if eligible else '',
                        eq23_predicted_cantelli_change=predicted_delta[j] if eligible else '',
                        eq23_sign_matches=bool(eligible) if eligible else ''))
                full_results[(method,stratum)] = (raw[:,-1].copy(),m[-1],v[-1],vdiag[-1],vcross[-1],score[-1])

            per_stratum_score, fail_rates, tie_rates, densities = map(np.asarray,
                (per_stratum_score,fail_rates,tie_rates,densities))
            for group,scope,weight in [
                ('Local',slice(0,n_local),w_local),('Distant',slice(n_local,None),w_distant),
                ('Joint',slice(None),w_joint),
            ]:
                score_by_k = weight @ per_stratum_score[scope]
                failure_by_k = weight @ fail_rates[scope]
                ties_by_k = weight @ tie_rates[scope]
                for j,k in enumerate(lengths):
                    summaries.append(dict(method=method,group=group,K=k,stratified_cantelli=score_by_k[j],
                                          weighted_nonpositive_fraction=failure_by_k[j],weighted_zero_fraction=ties_by_k[j]))
                if group == 'Joint':
                    continue
                mix = np.tensordot(weight,densities[scope],axes=1)
                np.testing.assert_allclose(mix@np.diff(HIST_EDGES),1,rtol=0,atol=1e-12)
                for k,values in zip(HIST_LENGTHS,mix):
                    hist_rows.extend(dict(method=method,stratum=group,K=k,left=left,right=right,density=y)
                                     for left,right,y in zip(HIST_EDGES[:-1],HIST_EDGES[1:],values))

    for g in STRATA:
        c,d = full_results[('C',g)],full_results[('D',g)]
        np.testing.assert_array_equal(c[0],d[0])
        np.testing.assert_allclose(c[1:],d[1:],rtol=1e-12,atol=1e-9)
    csv_rows('path_statistics.csv',rows)
    csv_rows('increment_statistics.csv',increments)
    csv_rows('stratified_scores.csv',summaries)
    csv_rows('margin_densities.csv',hist_rows)
    verified = sum(row['eq23_sign_matches']==True for row in increments)
    print(f'{len(rows)} method-stratum-length statistics, {verified} Eq. (23) comparisons verified; C/D agree at K=136.')


if __name__ == '__main__':
    main()
