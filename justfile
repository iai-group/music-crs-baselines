bm25_on_blindset:
    # BM25 baseline
    python run_inference_blindset.py --tid llama1b_bm25_blindset_A --batch_size 16

bert_on_blindset:
    # BERT baseline
    python run_inference_blindset.py --tid llama1b_bert_blindset_A --batch_size 16


bm25_on_devset:
    # BM25 baseline
    python run_inference_devset.py --tid llama1b_bm25_devset --batch_size 16

bert_on_devset:
    # BERT baseline
    python run_inference_devset.py --tid llama1b_bert_devset --batch_size 16


challenger_on_devset:
    # Challenger baseline
    python run_inference_devset.py --tid llama1b_challenger_devset --batch_size 10 --limit 30

challenger_on_blindset:
    # Challenger baseline
    python run_inference_blindset.py --tid llama1b_challenger_blindset_A --batch_size 16