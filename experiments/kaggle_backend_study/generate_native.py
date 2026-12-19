"""Keep original Microsoft distribution intact; generate marked derivatives."""
from pathlib import Path
import re,json,hashlib
ROOT=Path(__file__).resolve().parent
def generate():
 vendor=ROOT/'vendor/TRW_S-v1.3';out=ROOT/'derived';out.mkdir(exist_ok=True)
 if not (vendor/'typeTruncatedLinear.h').is_file():
  raise FileNotFoundError('Prepare the upstream TRW-S archive with prepare_dependencies.py --trws-zip before compiling the spatial backends.')
 notice='/* MODIFIED 2026-11-12 for noncommercial Census research.\nOriginal Microsoft notices and LICENSE.TXT remain applicable.\nChanges: exact SGM P1/P2 pairwise transform, shared-buffer support; compilation amalgamation omits unused explicit instantiations. */\n'
 s=(vendor/'typeTruncatedLinear.h').read_text(encoding='latin1')
 s=s.replace('TypeTruncatedLinear','TypeSGMPenalty').replace('__TYPETRUNCATEDLINEAR_H__','__TYPESGMPENALTY_H__')
 s=s.replace('return 0;\n}', 'return vectorMaxSizeInBytes;\n}',1)
 a=s.index('inline TypeSGMPenalty::REAL TypeSGMPenalty::Edge::UpdateMessage');b=s.index('inline void TypeSGMPenalty::Edge::AddColumn',a)
 s=s[:a]+'''inline TypeSGMPenalty::REAL TypeSGMPenalty::Edge::UpdateMessage(GlobalSize Kglobal, LocalSize Ksource, LocalSize Kdest, Vector* source, REAL gamma, int dir, void* buf)
{
 REAL* z=(REAL*)buf; REAL vmin=1e100;
 for(int k=0;k<Kglobal.m_K;k++){z[k]=gamma*source->m_data[k]-m_message.m_data[k];if(z[k]<vmin)vmin=z[k];}
 for(int k=0;k<Kglobal.m_K;k++){
  REAL v=z[k];if(k>0 && z[k-1]+m_alpha<v)v=z[k-1]+m_alpha;
  if(k+1<Kglobal.m_K && z[k+1]+m_alpha<v)v=z[k+1]+m_alpha;
  if(vmin+m_lambda<v)v=vmin+m_lambda;m_message.m_data[k]=v-vmin;
 }
 return vmin;
}

'''+s[b:]
 a=s.index('inline void TypeSGMPenalty::Edge::AddColumn');b=s.index('//////////////////////////////////////////////////////////////////////////////////',a)
 s=s[:a]+'''inline void TypeSGMPenalty::Edge::AddColumn(GlobalSize Kglobal, LocalSize Ksource, LocalSize Kdest, Label ksource, Vector* dest, int dir)
{
 assert(ksource>=0 && ksource<Kglobal.m_K);
 for(int k=0;k<Kglobal.m_K;k++)if(k!=ksource)dest->m_data[k]+=(k==ksource-1 || k==ksource+1)?m_alpha:m_lambda;
}

'''+s[b:]
 # The algorithm and internal vector arithmetic remain original double precision.
 s=s.replace('V_ij(ki, kj) = min { alpha_ij*|ki-kj|, lambda_ij }.','V_ij(ki,kj) = 0 if equal, alpha_ij if |ki-kj|=1, lambda_ij otherwise.\nMODIFIED: require lambda_ij >= alpha_ij, matching SGM P2 >= P1.')
 assert 'return vectorMaxSizeInBytes;' in s
 (out/'TypeSGMPenalty.h').write_text(notice+s,encoding='utf-8',newline='\n')
 body=['#include <cstdio>\n#include <cstdarg>\n#include <cmath>\n#include <vector>\n#include <algorithm>\n#include <stdexcept>\n#include "MRFEnergy.h"\n#include "TypeSGMPenalty.h"\n',
 'static int flushed_printf(const char* fmt,...){va_list a;va_start(a,fmt);int n=vprintf(fmt,a);va_end(a);fflush(stdout);return n;}\n#define printf flushed_printf\n']
 for name in ['MRFEnergy.cpp','ordering.cpp','treeProbabilities.cpp','minimize.cpp']:
  part=(vendor/name).read_text(encoding='latin1').replace('#include "instances.inc"','')
  body.append('\n// ORIGINAL SOURCE: '+name+'\n'+part)
 body.append('\n#undef printf\n')
 body.append((ROOT/'backend_native.cpp').read_text(encoding='utf-8'))
 (out/'backend_amalgamated.cpp').write_text(notice+'\n'.join(body),encoding='utf-8',newline='\n')
 hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*') if p.is_file() and p.name!='DERIVATIVE_MANIFEST.json'}
 (out/'DERIVATIVE_MANIFEST.json').write_text(json.dumps({'changes_date':'2026-11-12','license':'Microsoft Research Shared Source, noncommercial research; see vendor/TRW_S-v1.3/LICENSE.TXT','files':hashes},indent=2))
if __name__=='__main__':generate()
