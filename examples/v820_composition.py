"""Fresh composition pilot: new words and ordered prompts, no old test reuse."""
import itertools,json,random
WORDS="duck goat cow sheep fox wolf mouse rabbit tiger zebra monkey panda whale shark snake eagle".split()
def main():
    rng=random.Random(820)
    for x,y in itertools.product(WORDS,repeat=2):
        reverse=rng.random()<.5
        prompt=f"Repeat these two words in reverse order: {x} {y}" if reverse else f"Repeat these two words in order: {x} {y}"
        print(json.dumps({"instruction":prompt,"response":f"{y} {x}" if reverse else f"{x} {y}"}))
if __name__=="__main__": main()
