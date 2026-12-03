from .clean import fingerprint
def split_without_overlap(train_texts,val_texts):
    keys={fingerprint(x) for x in train_texts}; return list(train_texts),[x for x in val_texts if fingerprint(x) not in keys]
