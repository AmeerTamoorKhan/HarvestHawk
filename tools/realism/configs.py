# per real dataset: simulator crop, growth stage, ground resolution at the canopy (mm/px), altitude, tile size, quality
CFG = {
    'barley_ibis':                   dict(crop='spring_barley',    bbch=87, gsd=0.5, alt=1.8, px=640, q=dict(blur=0.9, noise=5.0, jpeg=85, sharp=2.0), view=dict(lean=0.8, exMinVis=0.75)),
    'spring_barley_4m_8m_100':       dict(crop='spring_barley',    bbch=72, gsd=0.95, alt=4.0, px=512, q=dict(blur=0.9, noise=5.0, jpeg=85, sharp=2.0), view=dict(lean=0.6)),
    'spring_wheat_4m_8m_100':        dict(crop='spring_wheat',     bbch=71, gsd=1.30, alt=6.0, px=512, q=dict(blur=0.7, noise=1.5, jpeg=93, sharp=1.5), view=dict(lean=0.6)),
    'winter_rye_4m_8m_640_100':      dict(crop='winter_rye',       bbch=71, gsd=0.95, alt=4.0, px=640, q=dict(blur=0.7, noise=1.5, jpeg=93, sharp=2.0), view=dict(lean=0.6)),
    'winter_triticale_4m_8m_640_100':dict(crop='winter_triticale', bbch=71, gsd=0.80, alt=4.0, px=640, q=dict(blur=0.9, noise=5.0, jpeg=85, sharp=2.0), view=dict(lean=0.6)),
    'winter_wheat_4m_8m_640_100':    dict(crop='winter_wheat',     bbch=65, gsd=0.80, alt=4.0, px=640, q=dict(blur=0.9, noise=5.0, jpeg=85, sharp=2.0), view=dict(lean=0.5)),
}
