from run_local_event_forecasting_llm import parse
for text in ['{"p":1.5}','{"p":10}','{"p":0.7oops}','{"p":true}','{"p":-0.1}','{"p":NaN}','0.7']:
    assert parse(text) is None,text
assert parse('{"p":0.7}')==.7
assert parse('{"p":1}')==1
assert parse('{"p":0}')==0
print('Strict JSON probability regression tests passed')
