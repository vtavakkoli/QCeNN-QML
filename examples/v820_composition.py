"""256 ordered/reversed word-pair prompts with group-disjoint partitions."""
import itertools,json,random
WORDS="duck goat cow sheep fox wolf mouse rabbit tiger zebra monkey panda whale shark snake eagle".split()
def records():
    rng=random.Random(820)
    groups=list(itertools.combinations(sorted(WORDS),2)); rng.shuffle(groups)
    validation=set(groups[:16]); test=set(groups[16:32])
    rows=[]
    for x,y in itertools.product(WORDS,repeat=2):
        group=tuple(sorted((x,y)))
        split="validation" if group in validation else "test" if group in test else "train"
        reverse=rng.random()<.5
        prompt=f"Repeat these two words in reverse order: {x} {y}" if reverse else f"Repeat these two words in order: {x} {y}"
        rows.append({"instruction":prompt,"response":f"{y} {x}" if reverse else f"{x} {y}","group":"|".join(group),"split":split})
    rng.shuffle(rows)
    return rows
if __name__=="__main__":
    for row in records(): print(json.dumps(row))
