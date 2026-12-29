# Third-Party Notices & Open-Source Licenses

DouApex v4 incorporates and adapts components and pretrained weights from the following open-source projects. All rights belong to their respective authors.

---

## 1. HyperDou (`ysyms/HyperDou`) — MIT License

- **Source**: https://github.com/ysyms/HyperDou
- **Pretrained Weights**: https://huggingface.co/ysyms/HyperDou (`hyperdou_net_v1.0_bf16.pt`, `search_value_v1.0.pt`)
- **Components Adapted in DouApex v4**:
  - `cpp/fsm134.hpp`: 134-action Prefix-Free Finite State Machine adapted strictly to Botzone `FightTheLandlord2` rules (`allow_dup_single_wings = false`).
  - `cpp/ftt_engine.hpp`: Pure C++17 BF16 inference port of `FTTActorV6` (Field-Temporal Transformer `FTT-L6`).
  - `cpp/open_value_engine.hpp`: Pure C++17 BF16 inference port of `OpeningValueNetV6` for Botzone win-rate auction calibration.

```text
MIT License

Copyright (c) 2026 ysyms

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. DouZero / DouZero-ResNet / AlphaDou Pretrained Baselines

- **DouZero**: https://github.com/kwai/DouZero (Apache-2.0 License)
- **DouZero-ResNet / SLBid**: Community ResNet-1D cardplay & supervised bidding checkpoints used as Brain B and auction ensemble backbone.
