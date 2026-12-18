import random, sys, subprocess, tempfile, time
sys.path.insert(0, '.')
from datasets import load_dataset

ds = load_dataset('bigcode/bigcodebench', split='v0.1.4')
rng = random.Random(2027)
idxs = list(range(len(ds))); rng.shuffle(idxs)
shown_syn = shown_ki = 0
for i in idxs:
    row = ds[i]
    cp = str(row['complete_prompt']).strip()
    canon = str(row['canonical_solution']).strip()
    tf = str(row['test']).strip()
    if not cp or not canon or not tf:
        continue
    script = cp + '\n' + canon
    try:
        compile(script, 'x', 'exec')
        syn = False
    except SyntaxError as e:
        syn = True
        msg = f'{e.msg} line {e.lineno}'
    if syn and shown_syn < 2:
        shown_syn += 1
        print('=== SYNTAX ERROR task', row['task_id'], msg)
        print('CP tail:', repr(cp[-100:]))
        print('CANON head:', repr(canon[:100]))
    if not syn and shown_ki < 2:
        test_code = (
            tf + '\n\n_r = unittest.TextTestRunner(verbosity=0).run('
            'unittest.TestLoader().loadTestsFromTestCase(TestCases))\n'
            'assert _r.wasSuccessful(), "unit tests failed"\n'
        )
        full = script + '\n\n' + test_code
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
            f.write(full)
            p = f.name
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, '-I', p], capture_output=True, text=True, timeout=60)
            print('=== RUN task', row['task_id'], 'rc:', r.returncode, f'{time.time()-t0:.1f}s')
            print('stderr tail:', r.stderr[-250:].replace('\n', ' | '))
        except subprocess.TimeoutExpired:
            print('=== RUN task', row['task_id'], 'TIMEOUT >60s')
        shown_ki += 1
    if shown_syn >= 2 and shown_ki >= 2:
        break
