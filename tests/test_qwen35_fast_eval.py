from qcenn_qml.qwen35_fast_eval import convert, question_prompt, label_tokens
import pytest


def test_piqa():
    row=convert("piqa",{"goal":"Question","sol1":"First","sol2":"Second","label":1},3,42)
    assert row["gold"]==1
    assert "B. Second" in question_prompt("piqa",row)


def test_gpqa_permutation():
    row={"Question":"Question","Correct Answer":"right",
         "Incorrect Answer 1":"wrong1","Incorrect Answer 2":"wrong2","Incorrect Answer 3":"wrong3"}
    a=convert("gpqa",row,5,42)
    assert a==convert("gpqa",row,5,42)
    assert a["choices"][a["gold"]]=="right"


def test_mmmlu():
    row=convert("mmmlu-de",{"Question":"Frage","A":"a","B":"b","C":"c","D":"d","Answer":"C"},0,42)
    assert row["gold"]==2
    assert question_prompt("mmmlu-de",row).endswith("Antwort:")


def test_unstable_answer_tokens_rejected():
    class Tokenizer:
        def encode(self,text,**kw):
            return list(range(len(text)))
    with pytest.raises(ValueError):
        label_tokens(Tokenizer(),"Answer:",2)
