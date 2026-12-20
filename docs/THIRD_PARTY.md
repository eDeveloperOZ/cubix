# Third-party notices

Cubix source carries Apache-2.0 terms in LICENSE and attribution in NOTICE.
The local build retrieves the following components. Their respective
notices travel with the app under Contents/Resources.

| Component | Pinned source | Notice |
| --- | --- | --- |
| Steel Metal and viewer | skild-ai/steel-metal at 7b26b7710090424dbf8b76e7f762de7d121d95af | LICENSE.steel, NOTICE.steel, AUTHORS.steel and THIRD_PARTY_NOTICES.steel.md |
| SO-101 model and meshes | TheRobotStudio/SO-ARM100 at 141aea7bcac2744d92998e30268c413202a56f96 | tabletop/assets/LICENSE.SO101 |
| Editor robot catalog | SteelViewerEditor, including Unitree G1 catalog references | G1-LICENSE.txt and SO101-LICENSE.txt in the editor resource bundle |
| MLX and Metal kernels | Apple MLX 0.32.5, macOS arm64 | LICENSE.mlx |
| MLX Swift and MLX C | ml-explore/mlx-swift 0.32.3 and its mlx-c submodule ebc88f10 | LICENSE.mlx-swift and LICENSE.mlx-c |
| Swift Numerics | apple/swift-numerics 1.1.1 | LICENSE.numerics |
| MetalSimRenderer | LuckyIYI/metal-sim-renderer a80d38a2fd9d1d02ecf38f88950697fb6097a45d | See below |

The editor uses a locally prepared build copy of the Steel sources.
Cubix modifies the SO-101 scene, contacts and tasks. The MLX C bridge
is adapted for the pinned runtime. Python build tools and the optional
dataset adapter environment remain outside the application.

## Renderer

The pinned renderer checkout contains no package-wide license file.
Confirm permission for redistribution before public packaging. The FXAA
source carries this separate notice from AntialiasingShaders.swift.

```text
Metal adaptation of the FXAA 3.11 quality edge search by Timothy Lottes.
Copyright (c) 2014, NVIDIA CORPORATION. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of NVIDIA CORPORATION nor the names of its contributors
  may be used to endorse or promote products derived from this software
  without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN
NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
