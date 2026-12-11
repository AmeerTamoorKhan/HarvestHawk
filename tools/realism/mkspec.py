import json, sys
from configs import CFG
tag = sys.argv[1]; n = int(sys.argv[2]); sets = sys.argv[3:] or list(CFG)
jobs = []
for ds in sets:
    c = CFG[ds]
    view = dict(cloudOverride=0.15); view.update(c.get('view', {}))
    jobs.append(dict(name=ds, crop=c['crop'], bbch=c['bbch'], gsd=c['gsd'], alt=c['alt'], px=c['px'], n=n, q=c['q'], seed=1, view=view, over=c.get('over', {})))
json.dump({'jobs': jobs}, open(f'spec_{tag}.json', 'w'))
