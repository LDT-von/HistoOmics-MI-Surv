"""Bounded read-only observer for the active five-fold W5 task. Never launches jobs."""
import time,json,subprocess,sys,io,contextlib
import report_native as r
import audit_native_progress as audit
def observe():
    until=time.monotonic()+96*3600
    prev=None
    errors=0
    locked=0
    while time.monotonic()<until:
        try:
            file=r.fetch(False,live=True)
            data=json.loads(file.read_text())
            assert prev is None or len(data['rows'])>=prev
            with contextlib.redirect_stdout(io.StringIO()) as part:
                r.write(file)
                audit.main(False)
            locked=0
            n=len(data['rows'])
            if prev!=n:
                print(time.strftime('%m-%d %H:%M'),part.getvalue().strip(),flush=True)
            if data['exit']=='0':
                assert n==50
                r.write(r.fetch(True))
                audit.main(True)
                return
            if data['exit'] is not None or not data['alive']:
                raise RuntimeError('Server job has exited before validation. Check sanitized status.')
            prev=n
            errors=0
            if '--once' in sys.argv:return
            time.sleep(240 if n<1 else 480)
        except PermissionError as ex:
            locked+=1
            print(time.strftime('%m-%d %H:%M'),'Local export locked, retry',locked,flush=True)
            if locked>=3 or '--once' in sys.argv:raise
            time.sleep(60)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as ex:
            errors+=1
            print(time.strftime('%m-%d %H:%M'),'Connection/collection failure',errors,flush=True)
            if errors>=3 or getattr(ex,'returncode',None) not in (None,255):raise
            time.sleep(150*errors)
    raise RuntimeError('Observation window ended. Check status without restarting the job.')
if __name__=='__main__':observe()
