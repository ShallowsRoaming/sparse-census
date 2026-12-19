"""Use the same embedded Arial type system in all Matplotlib paper figures."""
from matplotlib import rcParams, font_manager


def use_arial():
    font_manager.findfont('Arial', fallback_to_default=False)
    rcParams.update({
        'font.family': 'Arial',
        'font.sans-serif': ['Arial'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
        'mathtext.bfit': 'Arial:italic:bold',
        'mathtext.sf': 'Arial',
        'mathtext.cal': 'Arial',
        'mathtext.tt': 'Arial',
        'mathtext.fallback': 'stixsans',
        'pdf.fonttype': 42,
    })
