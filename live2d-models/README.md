# Live2D models (robot fork)

No model is kept in this public repo. The server serves this folder at `/live2d-models`, so it must exist.

- Open-license models (CC0, CC BY) are in the private repo's `vtuber-conf/live2d-models/`. The image's start-app links that folder over this one.
- Models that need a license (Live2D's samples `mao_pro`, `haru`, `shizuku`, and BOOTH models with their own terms) are in the private repo's `vtuber-conf/live2d-models-local/`. They are linked as `live2d-models-local/` and served at `/live2d-models-local` **only with `DEPLOY_MODE=local`**. In any other mode the VTuber neither lists nor serves them (`src/open_llm_vtuber/robot/local_models.py`, `FORK.md`).
