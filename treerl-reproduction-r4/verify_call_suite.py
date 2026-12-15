import json
from code_grader import judge
from score_eval import code_cases,unpack
f={'inputs':['[1,2,3]','[-1,2]'],'outputs':['6','1'],'fn_name':'total'}
positive=judge('class Solution:\n    def total(self, values):\n        return sum(values)',f)
negative=judge('class Solution:\n    def total(self, values):\n        return 1000000',f)
assert positive==(True,'pass') and negative==(False,'wrong_or_runtime'),(positive,negative)
function_problems=0;function_tests=0;incompatible=0
for row in code_cases().values():
    meta=row['metadata']
    if isinstance(meta,str):meta=json.loads(meta)
    if not (meta or {}).get('func_name'):continue
    function_problems+=1
    for case in unpack(row['public_test_cases'])+unpack(row['private_test_cases']):
        function_tests+=1
        try:
            args=[json.loads(line) for line in case['input'].split('\n')]
            gold=json.loads(case['output'])
        except (TypeError,ValueError):incompatible+=1
print('FUNCTION_GRADING_VERIFIED',positive,negative,'problems',function_problems,'case_count',function_tests,'incompatible',incompatible)
assert incompatible==0
