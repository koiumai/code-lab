# Inkling-2-Mini SQ-10 / Strata 4 GiB VRAM・8 GiB RAM 検証

2026-12-04、RTX 4090 (24564 MiB), RunPod Ubuntu 24.04 / CUDA 12.8、EPYC 7532 12 vCPU、100 GB Pod RAM。Strata v0.2.25、strata-inkling 0.1.73 CUDA12、SQ-10 (10,471,526,400 bytes) を公式配布から取得し双方の SHA-256 を確認。1 slot、32,768 context、FP8 KV。画像・draft sidecarなし。

**論理予算の検証**であり、GPUとRAMを物理的に4/8 GiBへ制限した実機テストではない。VRAMは nvidia-smi の200ms間隔のデバイス全体最大値、RAMは Linux child peak RSS (KiB)。ホスト全体・ページキャッシュ・別プロセスはRSSに含まれず、PodのRAMは100 GB。SSD tier のログは direct=1、swap=0。実際の4 GiB GPU、8 GiB cgroup、HAMi/LXCFSでの動作保証なし。測定は合成トークンのnative --benchで、実会話品質またはHTTP APIの性能を保証しない。

| 設定 | 入力/出力 | prefill tok/s | decode tok/s | VRAM MiB | peak RSS KiB |
|---|---:|---:|---:|---:|---:|
| RAM KV, expert VRAM 0 / RAM 4, chunk256 | 64/64 | 163.6 | 18.0 | 3482 | 8575652 (超過) |
| short: RAM KV, 0.5/3.5, chunk128 | 64/128 | 173.7 | **20.7** | 3608 | 8050876 |
| short 同設定 | 31744/128 | 210.3 | 11.9 | 3608 | 8052512 |
| GPU KV, 0.35/3.6, chunk128 | 31744/128 | 210.7 | 17.0 | 4148 (超過) | 7616660 |
| GPU KV, 0.25/4.1, chunk64 | 31744/128 | 130.7 | 17.3 | 4207 (超過) | 8138932 |
| conservative: GPU KV, 0/4.2, chunk128 | 31744/128 | 213.6 | 16.3 | 3894 | 8245216 |
| balanced: GPU KV, 0.15/4.1, chunk128 | 31744/128 | 217.6 | **17.0** | 4048 | 8139260 |
| balanced 同設定 | 64/128 | 175.5 | **19.4** | 3664 | 8141780 |

長文20 tok/sは未達。balanced は長文での計算速度と予算の両立を優先、short は短い入力の速度を優先。balanced の31Kは約146秒のprefillと7.54秒のdecode。VRAM/RAMを合わせた重み配置の指定に加え、KVの置き場所とprefill chunkを明示することが重要。全試行のCPUスレッドは12、VRAM planning reserveは20468 MiB、SSD tierは自動。--ssd-expertsを指定するとRAM expertsが0になったため使用しない。

## 再現
NVIDIA Container Toolkit、十分なSSD空き容量とCUDA対応ドライバが必要。モデルは[公式配布](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)の `Inkling-2-Mini-SQ-10.strata` を自分の `models/` に保存。SHA-256:
`ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934`

```sh
docker build -t inkling-sq10-4g8g .
docker run --rm --gpus '"device=0"' --ulimit memlock=-1:-1 \
  -v "$PWD/models:/models:ro" --env-file .env.example \
  -e VERIFY_MODEL=1 inkling-sq10-4g8g
# 31K actual input, balanced profile
docker run --rm --gpus '"device=0"' --ulimit memlock=-1:-1 \
  -v "$PWD/models:/models:ro" --env-file .env.example \
  -e PROMPT_LEN=31744 inkling-sq10-4g8g
```

Dockerfileは実測と同じRunPodベースと公式エンジンを固定。ただし実験環境のPodにネストDockerの権限がないため、Dockerfile自体をビルド・起動した検証は未実施。実測はそのベースで直接実行したエンジンの結果。GPUが1台だけ見える状態を前提とする。reserveは物理容量と4096 MiBの差を算出するが実測以外のGPUに対して保証しない。RAM上限はプロセスRSSの目安であり、`--memory=8g` の強制は別途検証必須。

`MODE=serve` は native engine のstdio protocolで、HTTP APIではない。HTTPが必要なら [公式Strata Dockerドキュメント](https://github.com/Niko1221/Strata/blob/v0.2.25/docs/DOCKER.md) のサーバーを使い、同じエンジン引数を明示したプロフィールで再計測する。HTTPサーバーの追加メモリも考慮する。

[Strata release](https://github.com/Niko1221/Strata/releases/tag/v0.2.25) / [SQ-10 model](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)。重みやエンジン本体はこのリポジトリに収録しない。
