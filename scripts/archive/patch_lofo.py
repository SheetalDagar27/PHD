#!/usr/bin/env python3
# One-time patch that created hirisk_pipeline3.py from hirisk_pipeline2.py (adds leave-one-family-out testing).
#   Kept for the record.
import sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep('rng = np.random.default_rng(7)\n', '''rng = np.random.default_rng(7)
FAMS = [("Bean common mosaic","Potyviridae"),("Bean yellow mosaic","Potyviridae"),("Cassava brown streak","Potyviridae"),("Chilli veinal","Potyviridae"),
 ("Leek yellow stripe","Potyviridae"),("Onion yellow dwarf","Potyviridae"),("Papaya ringspot","Potyviridae"),("Plum pox","Potyviridae"),
 ("Potato virus A","Potyviridae"),("Potato virus V","Potyviridae"),("Potato virus Y","Potyviridae"),("Soybean mosaic","Potyviridae"),
 ("Sugarcane mosaic","Potyviridae"),("Sweet potato feathery","Potyviridae"),("Turnip mosaic","Potyviridae"),("Watermelon mosaic","Potyviridae"),
 ("Wheat streak","Potyviridae"),("Zucchini yellow","Potyviridae"),("Garlic common latent","Betaflexiviridae"),("Potato virus S","Betaflexiviridae"),
 ("Grapevine berry inner","Betaflexiviridae"),("Grapevine Pinot gris","Betaflexiviridae"),("Grapevine rupestris stem","Betaflexiviridae"),
 ("Grapevine virus A","Betaflexiviridae"),("Cucumber green mottle","Virgaviridae"),("Pepper mild mottle","Virgaviridae"),("Tobacco mosaic","Virgaviridae"),
 ("Tomato brown rugose","Virgaviridae"),("Tomato mosaic","Virgaviridae"),("Citrus tristeza","Closteroviridae"),("Grapevine leafroll","Closteroviridae"),
 ("Cucurbit aphid","Solemoviridae"),("Potato leafroll","Solemoviridae"),("Turnip yellows","Solemoviridae"),("Rice yellow mottle","Solemoviridae"),
 ("Pepino mosaic","Alphaflexiviridae"),("Potato virus X","Alphaflexiviridae"),("Citrus yellow vein","Alphaflexiviridae"),
 ("Barley yellow dwarf","Tombusviridae"),("Grapevine rupestris vein","Tymoviridae")]
def fam(v): return next((f for k, f in FAMS if v.startswith(k)), v)
''')
rep('''    for mn, mf in MODELS.items():
        S_all''', '''    grp = np.array([fam(v) for v in vir])
    for mn, mf in MODELS.items():
        S_all''')
rep('''        for tv in dict.fromkeys(vir):
            te = vir == tv; tr = ~te
            if len(set(y[tr])) < 2: continue
            mdl = mf().fit(Xs[tr], y[tr])
            s = mdl.predict_proba(Xs[te])[:, 1] if hasattr(mdl, "predict_proba") else mdl.decision_function(Xs[te])
            S_all += list(s); T_all += list(y[te])
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], s)); k = max(1, math.ceil(0.2 * te.sum()))
                lifts.append(y[te][np.argsort(-s)[:k]].mean() / y[te].mean())''', '''        for tf in dict.fromkeys(grp):
            tem = grp == tf; tr = ~tem
            if len(set(y[tr])) < 2: continue
            mdl = mf().fit(Xs[tr], y[tr])
            sf = mdl.predict_proba(Xs[tem])[:, 1] if hasattr(mdl, "predict_proba") else mdl.decision_function(Xs[tem])
            idxf = np.where(tem)[0]; S_all += list(sf); T_all += list(y[tem])
            for tv in dict.fromkeys(vir[tem]):
                m2 = vir[idxf] == tv; yt = y[idxf][m2]; s = sf[m2]
                if len(set(yt)) == 2:
                    aucs.append(roc_auc_score(yt, s)); k = max(1, math.ceil(0.2 * m2.sum()))
                    lifts.append(yt[np.argsort(-s)[:k]].mean() / yt.mean())''')
rep('hirisk_lovo{SUF}.csv', 'hirisk_lofo{SUF}.csv')
rep('LEAVE-ONE-VIRUS-OUT [{sn}]', 'LEAVE-ONE-FAMILY-OUT [{sn}]')
open(p, "w").write(s); print("patched")
