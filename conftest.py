"""Fixtures shared by the software tests (sw/tests) and the RTL tests (tb)."""
import pytest
import torch
import torch.nn as nn
import torchvision

from sw.analytical import Network
from sw.capture import INPUT_SHAPE, fold_bn, layer_table, trace
from sw.quantize import calibrate, parameters, quantize, run_float, run_int, to_int8


@pytest.fixture(scope="session")
def traced():
    """Untrained MobileNetV2 with non-trivial BN parameters and statistics (no download).

    The statistics are measured from one train-mode pass rather than drawn at random:
    random statistics kill the signal, and the output then no longer depends on the input.
    """
    torch.manual_seed(0)
    model = torchvision.models.mobilenet_v2(weights=None)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            nn.init.uniform_(m.weight, 0.5, 1.5)
            nn.init.normal_(m.bias, 0.0, 0.5)
            m.momentum = 1.0  # running statistics := statistics of the next batch
    with torch.no_grad():
        model.train()(torch.randn(4, *INPUT_SHAPE[1:]))
    return trace(model)


@pytest.fixture(scope="session")
def quantized(traced):
    """Layer table, float parameters, calibration result and integer parameters of the test model."""
    folded = fold_bn(traced)
    layers = layer_table(folded)
    params = parameters(folded, layers)
    torch.manual_seed(0)
    qparams = calibrate(layers, params, torch.randn(4, *INPUT_SHAPE[1:]))
    return layers, params, qparams, quantize(layers, params, qparams)


@pytest.fixture(scope="session")
def model(quantized):
    """The test model as the fusion pass sees it: the network, its integer layers by name, and
    the int8 output of every layer for one random image."""
    layers, params, qparams, qlayers = quantized
    stem = layers[0].name
    torch.manual_seed(0)
    x = to_int8(run_float(layers[:1], params, torch.randn(INPUT_SHAPE))[stem][0], *qparams[stem])
    return Network(layers), dict(zip((l.name for l in layers[1:]), qlayers)), run_int(layers, qlayers, x)


@pytest.fixture(scope="session")
def resnet_layers():
    """Layer table of an untrained ResNet-18 (no download)."""
    return layer_table(fold_bn(trace(torchvision.models.resnet18(weights=None))))
