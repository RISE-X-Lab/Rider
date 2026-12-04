"""Fresh CPU process; request/result files avoid scorer stdout transport errors."""
import argparse
from contextlib import redirect_stdout
import os
import sys
from ..runtime.storage import read,write


def main():
    p=argparse.ArgumentParser();p.add_argument('request');p.add_argument('result');a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    request=read(a.request)
    from . import get
    adapter=get(request['benchmark']);options=request['options'];subset=request['subset']
    options['subset']=subset
    with redirect_stdout(sys.stderr):
        if request['operation']=='preflight':
            result=adapter.preflight(subset,options)
        elif request['operation']=='evaluate':
            result=adapter.evaluate(subset['tasks'],request['responses'],options)
        else:raise ValueError('Unknown scoring worker operation')
    write(a.result,result)


if __name__=='__main__':main()
