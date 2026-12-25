"""Find fixture seeds with no near-ties, looking only at llama.cpp's output.

A greedy token is only a fair check if the best logit is clearly ahead of the
second best: two correct implementations round differently and may disagree on
a near-tie.

Usage: python3 select_seeds.py /path/to/pinned/llama.cpp /path/to/reference-executable
"""
import generate
from export_reference import CASES, margin, reference_steps

for name, smallest in [('gqa', .05), ('q4km', .12)]:
    for seed in range(1000):
        data = generate.build(seed, *generate.FIXTURES[f'{name}.gguf'])
        if all(margin(step) >= smallest for case in CASES[name] for step in reference_steps(data, *case)):
            print(name, 'seed', seed, flush=True)
            break
