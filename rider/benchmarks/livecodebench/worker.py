"""Fresh tokenizer/framework-free official LCB process; never used for timing."""
import contextlib
import json
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'rider.benchmarks.livecodebench'
from .evaluator import verify_sources,passed_flag,parse_metadata

FORBIDDEN={'torch','transformers','tokenizers','filelock'}


def normalized(codegen,sample,completion,timeout):
    metrics,raw,metadata=codegen([sample],[[completion]],k_list=[1],num_process_evaluate=1,timeout=timeout)
    passed,tests=passed_flag(raw)
    detail=parse_metadata(metadata)
    if abs(float(metrics['pass@1'])-int(passed))>1e-10:
        raise ValueError('Official pass@1 differs from test-result flags')
    return dict(passed=passed,test_results=tests,official_metrics=metrics,official_metadata=detail,
        result='passed' if passed else 'timed out' if detail.get('error_code')==-3 else detail.get('error_message','failed'))


def known_controls(codegen):
    stdio={'input_output':json.dumps(dict(inputs=['2 3\n'],outputs=['5\n'],fn_name=None))}
    function={'input_output':json.dumps(dict(inputs=['2\n3'],outputs=['5'],fn_name='add'))}
    positive=normalized(codegen,stdio,'a,b=map(int,input().split())\nprint(a+b)',1)
    call=normalized(codegen,function,'class Solution:\n    def add(self,a,b):\n        return a+b',1)
    negative=normalized(codegen,stdio,'print(0)',1)
    timeout=normalized(codegen,stdio,'while True:\n    pass',1)
    if not positive['passed'] or not call['passed'] or negative['passed'] or timeout['passed']:
        raise RuntimeError('Official LCB control pass/fail values differ')
    if negative['official_metadata'].get('error_code')!=-2 or timeout['official_metadata'].get('error_code')!=-3:
        raise RuntimeError('Wrong-answer/timeout control failed for an unexpected reason')
    positive.update(name='positive',call_based_control=call)
    negative['name']='negative';timeout['name']='timeout'
    return [positive,negative,timeout]


def main():
    if sys.argv[1:]==['--self-check']:
        print(json.dumps(dict(cpu_only=True,forbidden_modules=sorted(FORBIDDEN.intersection(sys.modules)))))
        return
    if FORBIDDEN.intersection(sys.modules):
        raise RuntimeError('LCB worker inherited a tokenizer/framework import')
    request=json.load(sys.stdin)
    repo=verify_sources(request['evaluator_identity'])
    sys.path.insert(0,str(repo))
    with contextlib.redirect_stdout(sys.stderr):
        from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
        if FORBIDDEN.intersection(sys.modules):
            raise RuntimeError('Official evaluator import unexpectedly loaded a framework/tokenizer')
        if request['operation']=='controls':
            result=dict(operation='controls',results=known_controls(codegen_metrics))
        elif request['operation']=='check':
            result=normalized(codegen_metrics,request['sample'],request['completion'],request['timeout'])
            result.update(operation='check',task_id=request['task_id'],question_id=request['question_id'],code=request['completion'])
        else:
            raise ValueError('Unknown LCB worker operation')
    def scalar(value):
        if hasattr(value,'tolist'):return value.tolist()
        if hasattr(value,'item'):return value.item()
        raise TypeError(f'Unsupported official value: {type(value)}')
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,default=scalar))


if __name__=='__main__':
    main()
