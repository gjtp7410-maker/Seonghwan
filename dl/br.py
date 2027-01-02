import io,contextlib,warnings;warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/st/seed8.py').read().split("\nif __name__=='__main__':\n")[0])
np.savez('/tmp/dl/eb.npz',d=np.array([int(x.replace('-','')) for x in D_]),br=np.asarray(G['br'],float))
