# M1 results (2026-12-15, Bonsai-2-9B Q2_0, Prism fork CPU, ~16K prompts)

Answer agreement (sparse from question start, all 8 attention layers):
```

## prose (16372 tokens); dense answer: 'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room whi
  dense         IDENTICAL    answers 0/0  
  oracle:1024   differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  oracle_g:1024 differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm:512    differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm:1024   differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm:2048   differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm:4096   differs@44   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm_g:512  differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm_g:1024 differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm_g:2048 differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm_g:4096 differs@44   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  meansm_gs:1024 differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room
  meank:2048    differs@36   answers 0/0  'Old Joe Philpot, a weary and prematurely aged worker, secretly takes a drink of beer in his room 
  recent:4096   differs@5    answers 0/0  'Old Joe Philpot, exhausted from stripping walls and stained with paint, secretly takes a drink of

## code (13769 tokens); dense answer: 'The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer logic for a single 
  dense         IDENTICAL    answers 0/0  
  oracle:1024   differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation f
  oracle_g:1024 differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation f
  meansm:512    differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation f
  meansm:1024   differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation f
  meansm:2048   IDENTICAL    answers 0/0  
  meansm:4096   IDENTICAL    answers 0/0  
  meansm_g:512  differs@9    answers 0/0  'The last function, `emit_mtp`, handles the emission of tokens for the MTP (Multi-Token Per Pass) 
  meansm_g:1024 differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation f
  meansm_g:2048 IDENTICAL    answers 0/0  
  meansm_g:4096 IDENTICAL    answers 0/0  
  meansm_gs:1024 differs@21   answers 0/0  "The last function, `emit_mtp`, executes the Matrix-Transposed Product (MTP) layer's computation 
  meank:2048    IDENTICAL    answers 0/0  
  recent:4096   differs@9    answers 0/0  'The last function, `emit_mtp`, handles the emission of the MTP (Multi-Token Prediction) layer by 

## needle1 (16339 tokens); dense answer: '7391'
  dense         IDENTICAL    answers 1/1  
  oracle:1024   IDENTICAL    answers 1/1  
  oracle_g:1024 IDENTICAL    answers 1/1  
  meansm:512    IDENTICAL    answers 1/1  
  meansm:1024   IDENTICAL    answers 1/1  
  meansm:2048   IDENTICAL    answers 1/1  
  meansm:4096   IDENTICAL    answers 1/1  
  meansm_g:512  IDENTICAL    answers 1/1  
  meansm_g:1024 IDENTICAL    answers 1/1  
  meansm_g:2048 IDENTICAL    answers 1/1  
  meansm_g:4096 IDENTICAL    answers 1/1  
  meansm_gs:1024 IDENTICAL    answers 1/1  
  meank:2048    IDENTICAL    answers 1/1  
  recent:4096   differs@0    answers 0/1  '214'

## needle4 (16246 tokens); dense answer: 'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom and rye flour'
  dense         IDENTICAL    answers 4/4  
  oracle:1024   differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  oracle_g:1024 differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm:512    differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm:1024   differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm:2048   differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm:4096   differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm_g:512  differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm_g:1024 differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm_g:2048 differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm_g:4096 differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meansm_gs:1024 differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  meank:2048    differs@27   answers 4/4  'Oskarine Vell\nUnder the third green flowerpot\n147.825 megahertz\nCardamom'
  recent:4096   differs@0    answers 0/4  "The document does not contain information about a harbour pilot, a boathouse key, an expedition's

multihop per-group (sparse_v2):

## multihop (16346 tokens); dense answer: "Based on the text provided, the two items in Mira Castellan's locker are:\n\n1.  A green field no
  dense         IDENTICAL    answers 2/2  
  oracle_g:1024 differs@15   answers 2/2  "Based on the text provided, the two items in Mira Castellan's locker (number 482) are:\n\n1.  A *
  meansm_g:512  differs@15   answers 2/2  "Based on the text provided, the two items in Mira Castellan's locker (number 482) are:\n\n1.  A *
  meansm_g:1024 differs@15   answers 2/2  "Based on the text provided, the two items in Mira Castellan's locker (number 482) are:\n\n1.  A *
  meansm_g:2048 IDENTICAL    answers 2/2  
  meansm_g:4096 IDENTICAL    answers 2/2  
  meansm_gs:1024 differs@15   answers 2/2  "Based on the text provided, the two items in Mira Castellan's locker (number 482) are:\n\n1.  A 
  meank:2048    IDENTICAL    answers 2/2  
  recent:4096   differs@6    answers 0/2  'Based on the text provided, there is no mention of a character named "Mira Castellan" or a locker

needle4 at 8K/12K: dense, oracle:8192, meansm:8192, oracle:12288 all identical (32 tokens incl. 'and rye flour')
```


### needle1 (16339 prompt tokens, 132 query positions x 8 layers)

| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |
|---|---|---|---|---|---|---|---|
| oracle@512 | 0.760 | 0.335 | 0.299 | 0.481 | 0.279 | 0.109 (247) | 0.142 |
| oracle@1024 | 0.848 | 0.474 | 0.204 | 0.584 | 0.207 | 0.243 (247) | 0.309 |
| oracle@2048 | 0.922 | 0.637 | 0.129 | 0.701 | 0.140 | 0.567 (247) | 0.669 |
| oracle@4096 | 0.975 | 0.805 | 0.068 | 0.823 | 0.082 | 0.814 (247) | 0.882 |
| meank@512 | 0.723 | 0.275 | 0.344 | 0.425 | 0.316 | 0.109 (247) | 0.142 |
| meank@1024 | 0.819 | 0.401 | 0.240 | 0.530 | 0.232 | 0.259 (247) | 0.335 |
| meank@2048 | 0.904 | 0.568 | 0.150 | 0.650 | 0.150 | 0.506 (247) | 0.593 |
| meank@4096 | 0.968 | 0.757 | 0.080 | 0.784 | 0.089 | 0.806 (247) | 0.867 |
| meansm@512 | 0.727 | 0.300 | 0.320 | 0.437 | 0.318 | 0.117 (247) | 0.149 |
| meansm@1024 | 0.821 | 0.433 | 0.215 | 0.542 | 0.228 | 0.227 (247) | 0.279 |
| meansm@2048 | 0.905 | 0.601 | 0.136 | 0.667 | 0.146 | 0.449 (247) | 0.528 |
| meansm@4096 | 0.968 | 0.779 | 0.072 | 0.798 | 0.088 | 0.717 (247) | 0.784 |
| quest@512 | 0.634 | 0.231 | 0.402 | 0.362 | 0.364 | 0.036 (247) | 0.052 |
| quest@1024 | 0.757 | 0.355 | 0.296 | 0.477 | 0.265 | 0.162 (247) | 0.238 |
| quest@2048 | 0.865 | 0.520 | 0.191 | 0.607 | 0.182 | 0.344 (247) | 0.469 |
| quest@4096 | 0.950 | 0.715 | 0.098 | 0.753 | 0.111 | 0.587 (247) | 0.738 |
| recent@512 | 0.469 | 0.081 | 0.767 | 0.012 | 1.138 | 0.000 (247) | 0.000 |
| recent@1024 | 0.544 | 0.126 | 0.662 | 0.015 | 1.100 | 0.000 (247) | 0.000 |
| recent@2048 | 0.649 | 0.197 | 0.574 | 0.019 | 0.987 | 0.000 (247) | 0.000 |
| recent@4096 | 0.781 | 0.336 | 0.438 | 0.026 | 0.905 | 0.000 (247) | 0.000 |
| oracle_g@512 | 0.791 | 0.393 | 0.251 | 0.516 | 0.244 | 0.008 (247) | 0.118 |
| oracle_g@1024 | 0.873 | 0.529 | 0.168 | 0.622 | 0.178 | 0.069 (247) | 0.279 |
| oracle_g@2048 | 0.938 | 0.683 | 0.104 | 0.739 | 0.119 | 0.211 (247) | 0.549 |
| oracle_g@4096 | 0.982 | 0.839 | 0.053 | 0.851 | 0.064 | 0.571 (247) | 0.822 |
| meansm_g@512 | 0.751 | 0.347 | 0.263 | 0.463 | 0.281 | 0.016 (247) | 0.106 |
| meansm_g@1024 | 0.841 | 0.483 | 0.179 | 0.575 | 0.196 | 0.065 (247) | 0.258 |
| meansm_g@2048 | 0.919 | 0.644 | 0.112 | 0.695 | 0.130 | 0.198 (247) | 0.497 |
| meansm_g@4096 | 0.974 | 0.813 | 0.057 | 0.822 | 0.076 | 0.482 (247) | 0.760 |
| meansm_gs@512 | 0.749 | 0.343 | 0.270 | 0.452 | 0.291 | 0.008 (247) | 0.095 |
| meansm_gs@1024 | 0.840 | 0.482 | 0.181 | 0.567 | 0.199 | 0.061 (247) | 0.248 |
| meansm_gs@2048 | 0.919 | 0.643 | 0.112 | 0.693 | 0.130 | 0.186 (247) | 0.489 |
| meansm_gs@4096 | 0.974 | 0.813 | 0.057 | 0.821 | 0.076 | 0.478 (247) | 0.759 |


### needle4 (16246 prompt tokens, 159 query positions x 8 layers)

| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |
|---|---|---|---|---|---|---|---|
| oracle@512 | 0.766 | 0.335 | 0.280 | 0.471 | 0.276 | 0.367 (520) | 0.573 |
| oracle@1024 | 0.853 | 0.472 | 0.192 | 0.577 | 0.204 | 0.519 (520) | 0.715 |
| oracle@2048 | 0.925 | 0.634 | 0.125 | 0.690 | 0.139 | 0.777 (520) | 0.898 |
| oracle@4096 | 0.976 | 0.807 | 0.066 | 0.812 | 0.081 | 0.902 (520) | 0.961 |
| meank@512 | 0.728 | 0.278 | 0.335 | 0.407 | 0.337 | 0.377 (520) | 0.565 |
| meank@1024 | 0.822 | 0.406 | 0.224 | 0.518 | 0.243 | 0.583 (520) | 0.752 |
| meank@2048 | 0.907 | 0.574 | 0.148 | 0.642 | 0.162 | 0.808 (520) | 0.913 |
| meank@4096 | 0.969 | 0.762 | 0.077 | 0.776 | 0.093 | 0.931 (520) | 0.971 |
| meansm@512 | 0.731 | 0.303 | 0.295 | 0.421 | 0.305 | 0.340 (520) | 0.516 |
| meansm@1024 | 0.824 | 0.440 | 0.200 | 0.531 | 0.225 | 0.560 (520) | 0.700 |
| meansm@2048 | 0.907 | 0.600 | 0.130 | 0.653 | 0.152 | 0.787 (520) | 0.884 |
| meansm@4096 | 0.968 | 0.786 | 0.071 | 0.787 | 0.088 | 0.917 (520) | 0.956 |
| quest@512 | 0.642 | 0.239 | 0.388 | 0.323 | 0.389 | 0.313 (520) | 0.524 |
| quest@1024 | 0.761 | 0.358 | 0.287 | 0.434 | 0.301 | 0.435 (520) | 0.671 |
| quest@2048 | 0.869 | 0.526 | 0.172 | 0.576 | 0.205 | 0.571 (520) | 0.802 |
| quest@4096 | 0.953 | 0.723 | 0.091 | 0.730 | 0.112 | 0.725 (520) | 0.903 |
| recent@512 | 0.458 | 0.075 | 0.759 | 0.013 | 0.973 | 0.000 (520) | 0.000 |
| recent@1024 | 0.550 | 0.126 | 0.660 | 0.015 | 0.933 | 0.000 (520) | 0.000 |
| recent@2048 | 0.659 | 0.189 | 0.585 | 0.018 | 0.876 | 0.000 (520) | 0.000 |
| recent@4096 | 0.785 | 0.309 | 0.453 | 0.039 | 0.793 | 0.346 (520) | 0.347 |
| oracle_g@512 | 0.797 | 0.388 | 0.233 | 0.515 | 0.238 | 0.229 (520) | 0.527 |
| oracle_g@1024 | 0.877 | 0.525 | 0.160 | 0.617 | 0.173 | 0.375 (520) | 0.682 |
| oracle_g@2048 | 0.941 | 0.686 | 0.100 | 0.728 | 0.112 | 0.569 (520) | 0.813 |
| oracle_g@4096 | 0.983 | 0.843 | 0.052 | 0.841 | 0.063 | 0.829 (520) | 0.941 |
| meansm_g@512 | 0.756 | 0.347 | 0.245 | 0.454 | 0.269 | 0.190 (520) | 0.480 |
| meansm_g@1024 | 0.845 | 0.484 | 0.169 | 0.565 | 0.196 | 0.377 (520) | 0.653 |
| meansm_g@2048 | 0.920 | 0.641 | 0.107 | 0.686 | 0.130 | 0.629 (520) | 0.834 |
| meansm_g@4096 | 0.975 | 0.815 | 0.057 | 0.811 | 0.074 | 0.831 (520) | 0.932 |
| meansm_gs@512 | 0.753 | 0.345 | 0.247 | 0.448 | 0.271 | 0.187 (520) | 0.474 |
| meansm_gs@1024 | 0.844 | 0.484 | 0.170 | 0.562 | 0.196 | 0.377 (520) | 0.651 |
| meansm_gs@2048 | 0.920 | 0.641 | 0.107 | 0.685 | 0.130 | 0.629 (520) | 0.834 |
| meansm_gs@4096 | 0.975 | 0.815 | 0.057 | 0.810 | 0.074 | 0.831 (520) | 0.932 |


### multihop (16346 prompt tokens, 160 query positions x 8 layers)

| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |
|---|---|---|---|---|---|---|---|
| oracle@512 | 0.778 | 0.347 | 0.281 | 0.397 | 0.339 | 0.705 (511) | 0.865 |
| oracle@1024 | 0.861 | 0.479 | 0.194 | 0.517 | 0.237 | 0.822 (511) | 0.930 |
| oracle@2048 | 0.930 | 0.639 | 0.125 | 0.644 | 0.159 | 0.943 (511) | 0.980 |
| oracle@4096 | 0.978 | 0.806 | 0.067 | 0.786 | 0.090 | 0.984 (511) | 0.996 |
| meank@512 | 0.744 | 0.281 | 0.328 | 0.344 | 0.375 | 0.693 (511) | 0.806 |
| meank@1024 | 0.834 | 0.407 | 0.235 | 0.452 | 0.271 | 0.838 (511) | 0.913 |
| meank@2048 | 0.912 | 0.574 | 0.150 | 0.587 | 0.181 | 0.963 (511) | 0.987 |
| meank@4096 | 0.972 | 0.764 | 0.080 | 0.741 | 0.108 | 0.992 (511) | 0.998 |
| meansm@512 | 0.749 | 0.311 | 0.293 | 0.358 | 0.357 | 0.622 (511) | 0.750 |
| meansm@1024 | 0.835 | 0.443 | 0.204 | 0.470 | 0.255 | 0.785 (511) | 0.872 |
| meansm@2048 | 0.912 | 0.607 | 0.130 | 0.604 | 0.168 | 0.937 (511) | 0.967 |
| meansm@4096 | 0.971 | 0.785 | 0.070 | 0.758 | 0.098 | 0.988 (511) | 0.998 |
| quest@512 | 0.659 | 0.243 | 0.387 | 0.272 | 0.480 | 0.434 (511) | 0.662 |
| quest@1024 | 0.776 | 0.369 | 0.267 | 0.387 | 0.347 | 0.581 (511) | 0.788 |
| quest@2048 | 0.878 | 0.526 | 0.171 | 0.529 | 0.235 | 0.742 (511) | 0.892 |
| quest@4096 | 0.956 | 0.723 | 0.091 | 0.698 | 0.131 | 0.910 (511) | 0.972 |
| recent@512 | 0.483 | 0.076 | 0.772 | 0.019 | 1.062 | 0.000 (511) | 0.000 |
| recent@1024 | 0.569 | 0.125 | 0.705 | 0.022 | 1.014 | 0.000 (511) | 0.000 |
| recent@2048 | 0.669 | 0.197 | 0.584 | 0.027 | 0.936 | 0.000 (511) | 0.000 |
| recent@4096 | 0.803 | 0.333 | 0.434 | 0.036 | 0.883 | 0.000 (511) | 0.000 |
| oracle_g@512 | 0.807 | 0.399 | 0.234 | 0.450 | 0.293 | 0.515 (511) | 0.807 |
| oracle_g@1024 | 0.884 | 0.535 | 0.160 | 0.566 | 0.199 | 0.724 (511) | 0.901 |
| oracle_g@2048 | 0.945 | 0.687 | 0.101 | 0.694 | 0.128 | 0.873 (511) | 0.964 |
| oracle_g@4096 | 0.984 | 0.843 | 0.052 | 0.824 | 0.072 | 0.975 (511) | 0.995 |
| meansm_g@512 | 0.769 | 0.357 | 0.239 | 0.398 | 0.318 | 0.358 (511) | 0.696 |
| meansm_g@1024 | 0.854 | 0.490 | 0.168 | 0.511 | 0.219 | 0.628 (511) | 0.836 |
| meansm_g@2048 | 0.925 | 0.649 | 0.108 | 0.645 | 0.141 | 0.849 (511) | 0.948 |
| meansm_g@4096 | 0.976 | 0.814 | 0.057 | 0.790 | 0.082 | 0.967 (511) | 0.991 |
| meansm_gs@512 | 0.768 | 0.354 | 0.243 | 0.387 | 0.324 | 0.331 (511) | 0.672 |
| meansm_gs@1024 | 0.854 | 0.489 | 0.169 | 0.506 | 0.220 | 0.622 (511) | 0.832 |
| meansm_gs@2048 | 0.925 | 0.649 | 0.108 | 0.641 | 0.142 | 0.845 (511) | 0.947 |
| meansm_gs@4096 | 0.976 | 0.814 | 0.057 | 0.790 | 0.082 | 0.967 (511) | 0.991 |


### prose (16372 prompt tokens, 192 query positions x 8 layers)

| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |
|---|---|---|---|---|---|---|---|
| oracle@512 | 0.764 | 0.348 | 0.286 | 0.413 | 0.301 | - (0) | - |
| oracle@1024 | 0.852 | 0.485 | 0.193 | 0.525 | 0.221 | - (0) | - |
| oracle@2048 | 0.925 | 0.644 | 0.122 | 0.653 | 0.150 | - (0) | - |
| oracle@4096 | 0.976 | 0.808 | 0.065 | 0.789 | 0.088 | - (0) | - |
| meank@512 | 0.727 | 0.286 | 0.336 | 0.351 | 0.365 | - (0) | - |
| meank@1024 | 0.823 | 0.418 | 0.228 | 0.458 | 0.268 | - (0) | - |
| meank@2048 | 0.906 | 0.575 | 0.144 | 0.592 | 0.177 | - (0) | - |
| meank@4096 | 0.969 | 0.763 | 0.075 | 0.745 | 0.102 | - (0) | - |
| meansm@512 | 0.731 | 0.314 | 0.304 | 0.375 | 0.321 | - (0) | - |
| meansm@1024 | 0.825 | 0.447 | 0.207 | 0.486 | 0.239 | - (0) | - |
| meansm@2048 | 0.906 | 0.608 | 0.129 | 0.617 | 0.162 | - (0) | - |
| meansm@4096 | 0.968 | 0.788 | 0.068 | 0.763 | 0.094 | - (0) | - |
| quest@512 | 0.639 | 0.246 | 0.404 | 0.300 | 0.408 | - (0) | - |
| quest@1024 | 0.761 | 0.372 | 0.286 | 0.418 | 0.298 | - (0) | - |
| quest@2048 | 0.868 | 0.536 | 0.177 | 0.555 | 0.205 | - (0) | - |
| quest@4096 | 0.952 | 0.731 | 0.088 | 0.714 | 0.117 | - (0) | - |
| recent@512 | 0.456 | 0.085 | 0.713 | 0.037 | 0.939 | - (0) | - |
| recent@1024 | 0.550 | 0.135 | 0.637 | 0.045 | 0.905 | - (0) | - |
| recent@2048 | 0.659 | 0.208 | 0.552 | 0.058 | 0.850 | - (0) | - |
| recent@4096 | 0.787 | 0.335 | 0.436 | 0.113 | 0.750 | - (0) | - |
| oracle_g@512 | 0.795 | 0.403 | 0.238 | 0.467 | 0.260 | - (0) | - |
| oracle_g@1024 | 0.877 | 0.539 | 0.159 | 0.579 | 0.185 | - (0) | - |
| oracle_g@2048 | 0.941 | 0.691 | 0.099 | 0.703 | 0.124 | - (0) | - |
| oracle_g@4096 | 0.983 | 0.843 | 0.051 | 0.829 | 0.070 | - (0) | - |
| meansm_g@512 | 0.756 | 0.360 | 0.251 | 0.414 | 0.286 | - (0) | - |
| meansm_g@1024 | 0.845 | 0.494 | 0.175 | 0.531 | 0.206 | - (0) | - |
| meansm_g@2048 | 0.920 | 0.652 | 0.106 | 0.660 | 0.137 | - (0) | - |
| meansm_g@4096 | 0.974 | 0.819 | 0.055 | 0.796 | 0.077 | - (0) | - |
| meansm_gs@512 | 0.753 | 0.358 | 0.254 | 0.407 | 0.291 | - (0) | - |
| meansm_gs@1024 | 0.844 | 0.491 | 0.175 | 0.529 | 0.207 | - (0) | - |
| meansm_gs@2048 | 0.920 | 0.652 | 0.106 | 0.659 | 0.138 | - (0) | - |
| meansm_gs@4096 | 0.974 | 0.819 | 0.055 | 0.796 | 0.077 | - (0) | - |


### code (13769 prompt tokens, 179 query positions x 8 layers)

| selector@budget | mass median | mass p5 | layer out err p95 | answer-query mass p5 | answer-query err p95 | fact kept, all attending heads | fact kept, per head |
|---|---|---|---|---|---|---|---|
| oracle@512 | 0.784 | 0.421 | 0.231 | 0.509 | 0.251 | - (0) | - |
| oracle@1024 | 0.876 | 0.566 | 0.154 | 0.655 | 0.165 | - (0) | - |
| oracle@2048 | 0.946 | 0.722 | 0.089 | 0.792 | 0.096 | - (0) | - |
| oracle@4096 | 0.987 | 0.871 | 0.039 | 0.905 | 0.046 | - (0) | - |
| meank@512 | 0.725 | 0.364 | 0.286 | 0.440 | 0.302 | - (0) | - |
| meank@1024 | 0.831 | 0.502 | 0.197 | 0.575 | 0.211 | - (0) | - |
| meank@2048 | 0.920 | 0.665 | 0.118 | 0.716 | 0.137 | - (0) | - |
| meank@4096 | 0.978 | 0.833 | 0.056 | 0.853 | 0.072 | - (0) | - |
| meansm@512 | 0.733 | 0.385 | 0.253 | 0.457 | 0.282 | - (0) | - |
| meansm@1024 | 0.836 | 0.524 | 0.173 | 0.589 | 0.201 | - (0) | - |
| meansm@2048 | 0.922 | 0.685 | 0.107 | 0.727 | 0.131 | - (0) | - |
| meansm@4096 | 0.978 | 0.849 | 0.052 | 0.859 | 0.073 | - (0) | - |
| quest@512 | 0.586 | 0.255 | 0.413 | 0.238 | 0.600 | - (0) | - |
| quest@1024 | 0.726 | 0.393 | 0.276 | 0.384 | 0.447 | - (0) | - |
| quest@2048 | 0.858 | 0.561 | 0.186 | 0.578 | 0.297 | - (0) | - |
| quest@4096 | 0.960 | 0.752 | 0.110 | 0.810 | 0.185 | - (0) | - |
| recent@512 | 0.358 | 0.042 | 0.780 | 0.035 | 0.992 | - (0) | - |
| recent@1024 | 0.459 | 0.074 | 0.682 | 0.051 | 0.907 | - (0) | - |
| recent@2048 | 0.592 | 0.124 | 0.598 | 0.092 | 0.787 | - (0) | - |
| recent@4096 | 0.791 | 0.290 | 0.446 | 0.142 | 0.701 | - (0) | - |
| oracle_g@512 | 0.820 | 0.476 | 0.196 | 0.561 | 0.215 | - (0) | - |
| oracle_g@1024 | 0.901 | 0.620 | 0.128 | 0.697 | 0.140 | - (0) | - |
| oracle_g@2048 | 0.958 | 0.767 | 0.071 | 0.822 | 0.082 | - (0) | - |
| oracle_g@4096 | 0.991 | 0.899 | 0.031 | 0.922 | 0.039 | - (0) | - |
| meansm_g@512 | 0.762 | 0.425 | 0.221 | 0.490 | 0.249 | - (0) | - |
| meansm_g@1024 | 0.857 | 0.568 | 0.153 | 0.620 | 0.179 | - (0) | - |
| meansm_g@2048 | 0.934 | 0.724 | 0.090 | 0.751 | 0.122 | - (0) | - |
| meansm_g@4096 | 0.983 | 0.873 | 0.044 | 0.875 | 0.063 | - (0) | - |
| meansm_gs@512 | 0.758 | 0.418 | 0.225 | 0.476 | 0.258 | - (0) | - |
| meansm_gs@1024 | 0.856 | 0.566 | 0.152 | 0.617 | 0.180 | - (0) | - |
| meansm_gs@2048 | 0.934 | 0.723 | 0.091 | 0.749 | 0.122 | - (0) | - |
| meansm_gs@4096 | 0.983 | 0.873 | 0.044 | 0.875 | 0.065 | - (0) | - |
