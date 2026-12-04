"""LiveCodeBench code-prefill and the paper Python fence extraction."""
import re

PREFILL = 'code-prefill-v1'
PROTOCOL = dict(prompt_protocol=PREFILL, extraction_protocol='fenced-body-v1')
FENCE = chr(96) * 3
PREFIX = FENCE + 'python\n'
OPEN = re.compile(r'(?m)^[ \t]*' + FENCE + r'(?:python|py)[ \t]*\r?\n')
CLOSE = re.compile(r'(?m)^[ \t]*' + FENCE + r'[ \t]*(?:\r?\n|$)')


def messages(task):
    content=('You are an expert Python programmer. Solve the following programming problem.\n'
        'Return a complete, executable Python solution. Do not repeat the problem, '
        'instructions, or placeholder comments. Do not include explanations.\n\n'
        'Question:\n'+task['question_content']+'\n\n')
    starter=task.get('starter_code','')
    if starter:
        content+=('Use the required interface shown below. Include the completed class or function '
            'and any required imports.\nStarter code:\n'+PREFIX+starter+'\n'+FENCE+'\n')
    else:
        content+=('Read the input from standard input and write the required output to standard output. '
            'Implement the complete solution; do not hardcode the sample input or output.\n')
    return [dict(role='user',content=content)], PREFIX


def body_after(text, opening):
    body = text[opening.end():]
    close = CLOSE.search(body)
    return (body[:close.start()] if close else body).strip()


def extract(raw):
    prefilled = PREFIX + raw
    return body_after(prefilled, OPEN.match(prefilled))
