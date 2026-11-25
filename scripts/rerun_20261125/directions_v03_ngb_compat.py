"""Compatibility-only retry; preserves initial failure logs and frozen grid.

NGBoost 0.5.1's classifier has no early_stopping_rounds constructor argument.
The intended value was None (no early stopping), so omitting it preserves the
frozen learning procedure. This does not change settings based on test scores.
"""
import datetime
import shutil
from pathlib import Path
import ngboost
import directions_v03 as d
import core as c

def main():
    failures=d.OUT/'distribution_failures.json'
    for path in [failures,d.OUT/'distribution.log']:
        saved=path.with_name(path.stem+'.initial'+path.suffix)
        if not saved.exists():shutil.copy2(path,saved)
    source=Path(d.__file__)
    archived=d.OUT/'frozen_runner_initial.py'
    if not archived.exists():shutil.copy2(source,archived)
    original=ngboost.NGBClassifier
    def compatible(*args,**kwargs):
        assert kwargs.get('early_stopping_rounds') is None
        kwargs.pop('early_stopping_rounds',None)
        return original(*args,**kwargs)
    ngboost.NGBClassifier=compatible
    c.writejson(d.OUT/'ngboost_compatibility_retry.json',dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason='Unsupported NGBClassifier constructor keyword early_stopping_rounds=None; omit keyword to keep default no early stopping',frozen_protocol_sha256=c.sha(d.OUT/'frozen_protocol.json'),runner_unchanged=c.sha(source)==c.sha(archived),compatibility_code_sha256=c.sha(Path(__file__)),configuration_changes=[],initial_failures_preserved='distribution_failures.initial.json'))
    d.run('distribution')
if __name__=='__main__':main()
