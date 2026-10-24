#!/usr/bin/env python3
# Virus to family assignment used for leave-one-family-out testing.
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
