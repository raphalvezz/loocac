#!/usr/bin/env python3
"""
Exporta as políticas treinadas como tabelas para a demonstração interativa
(página estática que roda o simulador no navegador, sem servidor).

As políticas aprendidas não rodam no navegador; por isso o preço que cada uma
recomenda é calculado aqui, uma vez, e gravado em JSON:

  estatico    preço por política nos 144 contextos (aleatorio fica de fora: é
              sorteado na página). Políticas: meio_faixa, sl, bandido,
              thompson_tab, cql, oraculo_obs, oraculo.
  sequencial  preço por política em cada contexto, período (12) e reputação
              (grade de N_RHO pontos em [0,5; 1,5]); a página interpola na
              reputação. Políticas: meio_faixa, bandido, cql_g0, cql_g095,
              oraculo_miope, oraculo_pd. Inclui o ótimo exato da PD por contexto.

Semente 42 (dados do simulador v1.0) e CQL com --passos passos (20.000 por padrão:
na análise de sensibilidade, seção 9h do protocolo, deu as mesmas conclusões que
50.000). Também grava, para conferência, o % do ótimo de cada política calculado
pelo avaliador oficial e pela tabela interpolada.

Uso (em paralelo, uma parte por processo, depois juntar):
    python exportar_demo.py --parte estatico --saida tmp/demo
    python exportar_demo.py --parte seq --modelo venda_unica --politicas bandido cql_g0 --saida tmp/demo
    python exportar_demo.py --parte seq --modelo venda_unica --politicas cql_g095 --saida tmp/demo
    ...
    python exportar_demo.py --juntar tmp/demo --saida docs/demo/politicas.json
"""

import argparse
import glob
import json
import os

import numpy as np

import avaliar_politicas as av
import bandido as ban
import politicas as pol
import sequencial as sq
import simulador as sim

N_RHO = 41
RHOS = np.linspace(sq.RHO_MIN, sq.RHO_MAX, N_RHO)
SEMENTE = sim.SEED


def arred(x):
    return [float(f'{v:.6g}') for v in np.asarray(x, dtype=float).ravel()]


def estatico(args, cenarios):
    dados = sim.gerar_dados(cenarios, 5000, SEMENTE)
    estados = sim.contextos(cenarios)
    out = {}
    for modelo in av.MODELOS:
        otimo = av.lucros(av.consultar(pol.Oraculo(modelo, cenarios), estados), estados, cenarios, modelo)
        pols = [pol.MeioFaixa(modelo, cenarios), pol.SL(modelo, cenarios), ban.BandidoLGBM(modelo, cenarios),
                ban.BandidoTabular(modelo, cenarios, 'thompson'),
                pol.CQL(modelo, cenarios, n_passos=args.passos, avaliador=av.metrica_selecao(modelo, cenarios)),
                pol.OraculoObservavel(modelo, cenarios), pol.Oraculo(modelo, cenarios)]
        out[modelo] = {'precos': {}, 'pct_oficial': {}}
        for p in pols:
            p.treinar(dados, SEMENTE)
            precos = np.asarray(av.consultar(p, estados), dtype=float)
            out[modelo]['precos'][p.nome] = arred(precos)
            pct = 100 * av.lucros(precos, estados, cenarios, modelo) / otimo
            out[modelo]['pct_oficial'][p.nome] = float(pct.mean())
            print(f'  estatico {modelo:12s} {p.nome:13s} {pct.mean():6.1f}%', flush=True)
    return {'estatico': out}


def seq(args, cenarios):
    modelo = args.modelo
    avaliador = sq.Avaliador(cenarios, modelo)
    dados = sq.gerar_dados(cenarios, 200, SEMENTE, modelo)
    ctx = avaliador.contextos
    # grade completa: contexto x período x reputação
    grade = ctx.loc[ctx.index.repeat(sq.T * N_RHO)].reset_index(drop=True)
    grade['periodo'] = np.tile(np.repeat(np.arange(sq.T) / sq.T, N_RHO), len(ctx))
    grade['reputacao'] = np.tile(RHOS, len(ctx) * sq.T)
    fabricas = {
        'meio_faixa': lambda: pol.MeioFaixa(modelo, cenarios),
        'bandido': lambda: ban.BandidoLGBM(modelo, cenarios, extras=sq.EXTRAS),
        'cql_g0': lambda: pol.CQL(modelo, cenarios, n_passos=args.passos, gamma=0.0, extras=sq.EXTRAS,
                                  escala_recompensa='estado', avaliador=avaliador),
        'cql_g095': lambda: pol.CQL(modelo, cenarios, n_passos=args.passos, gamma=0.95, extras=sq.EXTRAS,
                                    escala_recompensa='estado', avaliador=avaliador),
        'oraculo_miope': lambda: sq.OraculoMiope(cenarios, modelo),
        'oraculo_pd': lambda: sq.OraculoPD(cenarios, modelo),
    }
    out = {'precos': {}, 'pct_oficial': {}, 'pct_tabela': {}}
    for nome in args.politicas:
        p = fabricas[nome]()
        if hasattr(p, 'treinar'):
            p.treinar(dados, SEMENTE)
        tabela = np.asarray(av.consultar(p, grade), dtype=float).reshape(len(ctx), sq.T, N_RHO)
        # política que não depende de período nem de reputação: um preço por contexto
        constante = np.allclose(tabela, tabela[:, :1, :1], rtol=1e-9)
        out['precos'][nome] = arred(tabela[:, 0, 0] if constante else tabela)
        oficial = float(np.mean(avaliador.pct(p)))

        def pela_tabela(estados):  # o que a página faz: interpolação linear na reputação
            t = np.minimum(np.rint(estados['periodo'].to_numpy() * sq.T).astype(int), sq.T - 1)
            return np.array([np.interp(r, RHOS, tabela[i, tt]) for i, (tt, r) in
                             enumerate(zip(t, estados['reputacao'].to_numpy()))])
        total, _ = avaliador.simular(pela_tabela)
        out['pct_oficial'][nome] = oficial
        out['pct_tabela'][nome] = float(np.mean(100 * total / avaliador.otimo))
        print(f'  seq {modelo:12s} {nome:13s} oficial {oficial:6.2f}%  tabela {out["pct_tabela"][nome]:6.2f}%',
              flush=True)
    out['otimo_pd'] = arred(avaliador.otimo)
    out['p_ref'] = arred(avaliador.p_ref)
    return {'sequencial': {modelo: out}}


def juntar(pasta, saida, cenarios):
    final = {'versao_simulador': sim.VERSAO, 'semente': SEMENTE, 'T': sq.T, 'kappa': sq.KAPPA,
             'lambda': sq.LAMBDA, 'rho': [sq.RHO_MIN, sq.RHO_MAX, sq.RHO_0], 'rhos': arred(RHOS),
             'cenarios': cenarios, 'regioes': sim.REGIOES, 'plataformas': sim.PLATAFORMAS,
             'elasticidade_regiao': sim.ELASTICIDADE_REGIAO, 'elasticidade_plataforma': sim.ELASTICIDADE_PLATAFORMA,
             'inclinacao_wtp': sim.INCLINACAO_WTP, 'centro_wtp': sim.CENTRO_WTP, 'churn_base': sim.CHURN_BASE,
             'elasticidade_churn': sim.ELASTICIDADE_CHURN, 'sigma_ruido': sim.SIGMA_RUIDO,
             'estatico': {}, 'sequencial': {}}
    passos = set()
    for arq in sorted(glob.glob(os.path.join(pasta, '*.json'))):
        parte = json.load(open(arq))
        passos.add(parte.pop('passos_cql'))
        for k, v in parte.get('estatico', {}).items():
            final['estatico'][k] = v
        for modelo, v in parte.get('sequencial', {}).items():
            alvo = final['sequencial'].setdefault(modelo, {'precos': {}, 'pct_oficial': {}, 'pct_tabela': {}})
            for chave in ('precos', 'pct_oficial', 'pct_tabela'):
                alvo[chave].update(v[chave])
            alvo['otimo_pd'], alvo['p_ref'] = v['otimo_pd'], v['p_ref']
    final['passos_cql'] = sorted(passos)
    os.makedirs(os.path.dirname(saida) or '.', exist_ok=True)
    with open(saida, 'w') as f:
        json.dump(final, f, separators=(',', ':'), ensure_ascii=False)
    print(f'✓ {saida} ({os.path.getsize(saida) / 1e6:.1f} MB)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parte', choices=['estatico', 'seq'])
    ap.add_argument('--modelo', choices=sq.MODELOS)
    ap.add_argument('--politicas', nargs='+', default=['meio_faixa', 'bandido', 'cql_g0', 'cql_g095',
                                                       'oraculo_miope', 'oraculo_pd'])
    ap.add_argument('--passos', type=int, default=20000)
    ap.add_argument('--juntar', metavar='PASTA')
    ap.add_argument('--saida', required=True)
    args = ap.parse_args()
    cenarios = sim.CENARIOS_ARTIGO
    if args.juntar:
        return juntar(args.juntar, args.saida, cenarios)
    res = estatico(args, cenarios) if args.parte == 'estatico' else seq(args, cenarios)
    res['passos_cql'] = args.passos
    os.makedirs(args.saida, exist_ok=True)
    nome = args.parte if args.parte == 'estatico' else f"seq_{args.modelo}_{'_'.join(args.politicas)}"
    with open(os.path.join(args.saida, nome + '.json'), 'w') as f:
        json.dump(res, f, separators=(',', ':'))


if __name__ == '__main__':
    main()
