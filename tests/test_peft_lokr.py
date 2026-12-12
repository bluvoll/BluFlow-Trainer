"""PEFT LoKr factorization, training, and external dense-factor scaling."""
import copy
import pytest
import torch
from safetensors.torch import load_file
from peft import LoKrConfig
from peft.tuners.lokr.layer import Linear

from test_moss_image import tiny, inputs
from trainer.training.params import AdapterConfig,apply_adapter
from trainer.modeling.export import export_checkpoint
from trainer.training.adapter_loading import load_adapter_weights
from trainer.training.config import Config
from trainer.data.dataset import DatasetConfig


@pytest.mark.parametrize('rank,dense,expected',[(32,False,32*(3072+16384)+1),(8192,True,3072*16384+1)])
def test_factor_one_does_not_alone_mean_full_rank(rank,dense,expected):
    with torch.device('meta'):
        layer=Linear(torch.nn.Linear(3072,16384,bias=False),'default',r=rank,alpha=rank,
                     config=LoKrConfig(r=rank,alpha=rank,decompose_factor=1))
    assert ('default' in layer.lokr_w2)==dense
    assert layer.lokr_w1['default'].shape==(1,1)
    assert sum(p.numel() for n,p in layer.named_parameters() if 'lokr_' in n)==expected


@pytest.mark.parametrize('factor,rank',[(1,2),(1,100),(4,100),(-1,2)])
@pytest.mark.parametrize('scale',[.5,.85])
def test_lokr_training_export_matches_inference_and_resume(tmp_path,factor,rank,scale):
    torch.manual_seed(123)
    model=tiny();fresh=copy.deepcopy(model)
    cfg=Config(dataset=DatasetConfig(path=str(tmp_path)))
    cfg.train.model_family='moss_image'
    cfg.adapter=AdapterConfig(kind='lokr',rank=rank,alpha=rank*scale,lokr_factor=factor,moss_train_text_refiner=False)
    apply_adapter(model,cfg.adapter);apply_adapter(fresh,cfg.adapter)
    xs,t,text,mask=inputs()
    original=model(xs,t,(text,mask))[0]
    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01)
    frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    for _ in range(3):
        loss=sum(x.square().mean() for x in model(xs,t,(text,mask))[0]);loss.backward();opt.step();opt.zero_grad()
    updated=model(xs,t,(text,mask))[0]
    assert any(not torch.equal(a,b) for a,b in zip(original,updated))
    for n,p in model.named_parameters():
        if n in frozen:torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
    export_checkpoint(model,tmp_path,'lokr',cfg,torch.float32,3)
    file=tmp_path/'lokr.safetensors';state=load_file(file)
    for name,module in model.named_modules():
        if not hasattr(module,'lokr_w1'):continue
        prefix='diffusion_model.'+name
        # Reconstruct exactly as Comfy/Forge do, including their dense alpha rule.
        dim=None
        if prefix+'.lokr_w1' in state:w1=state[prefix+'.lokr_w1']
        else:
            a,b=state[prefix+'.lokr_w1_a'],state[prefix+'.lokr_w1_b'];w1=a@b;dim=b.shape[0]
        if prefix+'.lokr_w2' in state:w2=state[prefix+'.lokr_w2']
        else:
            a,b=state[prefix+'.lokr_w2_a'],state[prefix+'.lokr_w2_b'];w2=a@b;dim=b.shape[0]
        scale=state[prefix+'.alpha']/dim if dim is not None else 1.
        actual=torch.kron(w1,w2)*scale
        torch.testing.assert_close(actual,module.get_delta_weight('default'))
    load_adapter_weights(fresh,file)
    for a,b in zip(updated,fresh(xs,t,(text,mask))[0]):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    if rank==100:
        # Dense tensor shapes stay identical after a rank change; alpha/r does not.
        wrong=tiny();changed=copy.deepcopy(cfg.adapter);changed.rank=200;apply_adapter(wrong,changed)
        with pytest.raises(ValueError,match='rank differs'):load_adapter_weights(wrong,file)


@pytest.mark.parametrize('initialization',['peft','lycoris'])
def test_factor_one_initialization_controls_first_update(initialization):
    cfg=AdapterConfig(kind='lokr',rank=32,alpha=32,lokr_factor=1,lokr_init=initialization)
    layer=Linear(torch.nn.Linear(16,16,bias=False),'default',r=32,alpha=32,config=cfg.build())
    assert torch.count_nonzero(layer.get_delta_weight('default'))==0
    layer(torch.randn(8,16)).square().mean().backward()
    w1_grad=layer.lokr_w1['default'].grad.abs().sum().item()
    w2_grad=layer.lokr_w2['default'].grad.abs().sum().item()
    assert (w1_grad>0)==(initialization=='peft')
    assert (w2_grad>0)==(initialization=='lycoris')


def test_lokr_initialization_shared_gui_roundtrip(tmp_path):
    from trainer.gui import bridge
    from trainer.ui_core.config import evaluate
    from trainer.training.config import load_config
    flat=bridge.defaults()|{'dataset.path':str(tmp_path),'train.model_family':'moss_image',
        'adapter.kind':'lokr','adapter.lokr_factor':1,'adapter.rank':10000,
        'adapter.alpha':10000.,'adapter.lokr_init':'lycoris'}
    assert evaluate(flat)['valid']
    file=tmp_path/'lokr.toml';bridge.write_toml(file,flat)
    assert load_config(file).adapter.build().init_weights=='lycoris'


@pytest.mark.skipif(__import__('os').environ.get('BLUFLOW_GPU_TESTS')!='1',reason='GPU opt-in')
def test_peft_lokr_bf16_compiled_frozen_storage():
    from trainer.modeling.moss_image import MOSSImage,MOSSParams
    from trainer.training.quant import QuantConfig,quantize_module
    from trainer.training.params import build_adapter_param_groups,ComponentLRs
    from trainer.training.optim import build_optimizer
    from trainer.training.config import OptimizerConfig
    from trainer.training.distributed import model_storage
    device=torch.device('cuda');torch.manual_seed(321)
    model=MOSSImage(MOSSParams(dim=256,ffn_dim=512,num_heads=4,num_layers=6,text_dim=64,latent_channels=8)).to(device,torch.bfloat16)
    quantize_module(model,QuantConfig(mode='frozen',weights_dtype='uint8',use_quantized_matmul=False),device,torch.bfloat16,False)
    apply_adapter(model,AdapterConfig(kind='lokr',rank=64,alpha=64,lokr_factor=4,lokr_init='lycoris',dtype='bfloat16',moss_train_text_refiner=False))
    model.configure_execution(True,compile_mode='default',attention_backend='torch_varlen')
    groups=build_adapter_param_groups(model,ComponentLRs(),1e-4)
    opt=build_optimizer(groups.groups,OptimizerConfig(kind='came',lr=1e-4))
    before={n:t.clone() for n,t in model_storage(model) if 'lokr_' not in n}
    adapters={n:p.clone() for n,p in model.named_parameters() if p.requires_grad}
    from test_sdnq_finetune_matmul import step
    for i in range(3):step(model,opt,device,i)
    for n,t in model_storage(model):
        if n in before:torch.testing.assert_close(t,before[n],rtol=0,atol=0)
    assert any(not torch.equal(adapters[n],p) for n,p in model.named_parameters() if n in adapters)
    assert all(torch.isfinite(p).all() for p in model.parameters() if p.requires_grad)
    print('PASS PEFT LoKr BF16 compiled UINT8-storage base unchanged; adapter updates finite',flush=True)
    torch._dynamo.reset()


def test_peft_lokr_moss_width_3072_standard_sdnq():
    from types import SimpleNamespace
    from peft import inject_adapter_in_model
    from sdnq import SDNQConfig, apply_sdnq_to_module
    from trainer.training.quant import QuantConfig, quantize_module, quantized_layer_report

    class WideMOSS(torch.nn.Module):
        model_family = 'moss_image'
        params = SimpleNamespace(num_layers=4)

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([
                torch.nn.ModuleDict({
                    'proj': torch.nn.ModuleDict({
                        'q': torch.nn.Linear(3072 if i == 1 else 32, 3072 if i == 1 else 32, bias=False)
                    })
                })
                for i in range(4)
            ])

        def add_adapter(self, config):
            inject_adapter_in_model(config, self)

    torch.manual_seed(7)
    # 1. Real QuantConfig(preset='standard') at MOSS width 3072 (group_size=0 -> 3D [3072, 3, 1024] grouped storage).
    model = WideMOSS().to(torch.bfloat16)
    model = quantize_module(model, QuantConfig(preset='standard'), torch.device('cpu'), torch.bfloat16)
    assert quantized_layer_report(model)[0] == 1
    q_weight = model.layers[1]['proj']['q'].weight
    storage = getattr(q_weight, 'weight', q_weight)
    assert tuple(storage.shape) == (3072, 3, 1024)
    apply_adapter(
        model,
        AdapterConfig(kind='lokr', rank=16, alpha=16, lokr_factor=4,
                      components=['image_attn'], moss_train_text_refiner=False),
    )
    layer = model.layers[1]['proj']['q']
    assert layer.get_delta_weight('default').shape == (3072, 3072)
    x = torch.randn(2, 3072, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 3072) and torch.isfinite(y).all()
    y.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.float().norm().item() > 0
    grads = [p.grad for p in layer.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.float().norm().item() > 0 for g in grads)

    # 2. Direct 3D base_layer.weight shape [3072, 3, 1024] from SDNQ storage-only quantization.
    model3d = WideMOSS().to(torch.bfloat16)
    sdnq_cfg = SDNQConfig(
        weights_dtype='uint8', group_size=0, use_quantized_matmul=False,
        modules_to_not_convert=['.layers.0.', '.layers.2.', '.layers.3.'],
        add_skip_keys=True, quantization_device=torch.device('cpu'),
        return_device=torch.device('cpu'), is_training=False,
    )
    model3d, _ = apply_sdnq_to_module(model3d, sdnq_cfg, torch_dtype=torch.bfloat16)
    assert tuple(model3d.layers[1]['proj']['q'].weight.shape) == (3072, 3, 1024)
    apply_adapter(
        model3d,
        AdapterConfig(kind='lokr', rank=16, alpha=16, lokr_factor=4,
                      components=['image_attn'], moss_train_text_refiner=False),
    )
    layer3d = model3d.layers[1]['proj']['q']
    assert tuple(layer3d.get_base_layer().weight.shape) == (3072, 3, 1024)
    assert layer3d.get_delta_weight('default').shape == (3072, 3072)
    x3d = torch.randn(2, 3072, dtype=torch.bfloat16)
    y3d = layer3d(x3d)
    assert y3d.shape == (2, 3072) and torch.isfinite(y3d).all()
    y3d.float().square().mean().backward()
    grads3d = [p.grad for p in layer3d.parameters() if p.requires_grad]
    assert grads3d and all(g is not None and torch.isfinite(g).all() for g in grads3d)
    assert any(g.float().norm().item() > 0 for g in grads3d)


def test_peft_lokr_zero_module_dropout_deterministic_non_skip(monkeypatch):
    torch.manual_seed(19)
    model = tiny()
    apply_adapter(
        model,
        AdapterConfig(kind='lokr', rank=4, alpha=4, lokr_factor=4, dropout=0.0,
                      components=['image_attn'], moss_train_text_refiner=False),
    )
    layer = model.layers[0].proj['q']
    assert layer.module_dropout['default'] == 0.0
    assert layer.rank_dropout['default'] == 0.0
    with torch.no_grad():
        for p in layer.parameters():
            if p.requires_grad:
                p.fill_(0.05)
    assert layer.get_delta_weight('default').abs().sum().item() > 0

    x = torch.randn(4, 32)
    layer.eval()
    expected = layer(x)
    base_only = layer.get_base_layer()(x)
    assert not torch.allclose(expected, base_only)

    # In training mode with module_dropout=0, forward must never consume RNG or skip the adapter.
    layer.train()
    rng_before = torch.get_rng_state().clone()
    out = layer(x)
    assert torch.equal(torch.get_rng_state(), rng_before)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # Even if torch.rand draws exact 0.0 (where `0.0 > 0.0` would be False), LoKr must not skip.
    monkeypatch.setattr(torch, 'rand', lambda *args, **kwargs: torch.zeros(*args, **kwargs))
    out_zero = layer(x)
    torch.testing.assert_close(out_zero, expected, rtol=0, atol=0)
