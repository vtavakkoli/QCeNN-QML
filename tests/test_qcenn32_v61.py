"""V6.1 numerical, checkpoint isolation and tiny native-decoder regression tests."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from qcenn_qml.qcenn32_v61 import (checked_layers, block_quantize, TrainBackend,
    scoped_qfull, verify_scoped_routes)
from qcenn_qml.qcenn32_v60_integer import encode_rows
from qcenn_qml.qwen35_hybrid import Bank
from qcenn_qml.qwen35_final import Calibration
from qcenn_qml.qwen35_extended import decoder_modules
from train_qcenn32_v61 import freeze_except, layer_state, save_layer, load_layer
from run_qwen35_final import dump

def test_block_qat_matches_two_limb_integer_and_ste():
    x=torch.tensor([[.23,-.93,.7,1.3,0.,-.18,3.,.006,2.],
                    [0.,0.,0.,0.,-5.,.8,.019,-.02,-.6]],requires_grad=True)
    for bits in (4,5):
        y=block_quantize(x,4,bits)
        blocks=[]
        for j in range(0,x.shape[-1],4):
            d,s,r=encode_rows(x.detach().numpy()[:,j:j+4],bits)
            blocks.append((d[0].astype(np.float64)+r*d[1])*s[:,None])
        ref=np.concatenate(blocks,-1)
        np.testing.assert_allclose(y.detach().numpy(),ref,rtol=1e-6,atol=1e-7)
        y.sum().backward()
        torch.testing.assert_close(x.grad,torch.ones_like(x))
        x.grad=None

def test_invalid_scope():
    for layers in ([],[0,0],[24],[-1]):
        with pytest.raises(ValueError): checked_layers(layers)

def tiny_model():
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    torch.manual_seed(7); torch.set_num_threads(1)
    cfg=Qwen3_5TextConfig(vocab_size=64,hidden_size=64,intermediate_size=128,
        num_hidden_layers=24,num_attention_heads=2,num_key_value_heads=1,head_dim=32,
        linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,
        linear_value_head_dim=16,linear_conv_kernel_dim=4,
        layer_types=["full_attention" if i%4==3 else "linear_attention" for i in range(24)],
        max_position_embeddings=64,rope_parameters={"rope_type":"default","rope_theta":10000.,
            "partial_rotary_factor":.25,"mrope_section":[2,1,1]},use_cache=False)
    cfg._attn_implementation="eager"
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__(); self.lm=Qwen3_5ForCausalLM(cfg)
            self.config=SimpleNamespace(text_config=cfg)
        def forward(self,**kw): return self.lm(**kw)
    return Wrapper().eval().requires_grad_(False)

@pytest.mark.parametrize("target",[0,3])
def test_native_isolation_gradients_and_restoration(target):
    model=tiny_model(); bank=Bank(model,rank=2); cal=Calibration(model)
    params=freeze_except(model,bank,cal,{target})
    layers=decoder_modules(model)
    original={i:[(m,m.forward) for m in layer.modules()] for i,layer in enumerate(layers)}
    x=torch.tensor([[1,2,3]])
    with torch.no_grad(): before=model(input_ids=x,use_cache=False).logits
    b=TrainBackend(shots=65536,noise=0.,seed=1,device="cpu",block=8,integer_block=8)
    with scoped_qfull(model,bank,cal,b,{target}):
        for i,mods in original.items():
            if i!=target:
                assert all(m.forward==f for m,f in mods)
        z=model(input_ids=x,use_cache=False).logits
    assert verify_scoped_routes(b,{target})==[target]
    assert torch.isfinite(z).all()
    z.square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for i,m in bank.layers.items() if int(i)!=target for p in m.parameters())
    for mods in original.values(): assert all(m.forward==f for m,f in mods)
    with torch.no_grad(): after=model(input_ids=x,use_cache=False).logits
    torch.testing.assert_close(after,before,rtol=0,atol=0)

def test_layer_checkpoint_contains_only_target(tmp_path):
    model=tiny_model(); bank=Bank(model,rank=2); cal=Calibration(model)
    with torch.no_grad(): bank.layers["3"].out.gain.fill_(.123)
    sha=save_layer(tmp_path,bank,cal,3)
    contract={"test":"isolated"}
    from qcenn_qml.qcenn32_v61 import VERSION
    dump(tmp_path/"report.json",{"status":"COMPLETE","version":VERSION,"layer":3,
        "candidate_sha256":sha,"contract":contract})
    other=Bank(model,rank=2); other_cal=Calibration(model)
    snapshot={k:v.clone() for k,v in layer_state(other,other_cal,0).items()}
    load_layer(tmp_path,other,other_cal,3,contract)
    for k,v in layer_state(bank,cal,3).items():
        torch.testing.assert_close(v,layer_state(other,other_cal,3)[k])
    for k,v in snapshot.items(): torch.testing.assert_close(v,layer_state(other,other_cal,0)[k])
