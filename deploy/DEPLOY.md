# Build, run, deploy, roll back

The Docker build context is the folder that contains both `Project_RAG/` and `yukta/` (`/home/app/rl`), because the image installs
`yukta` from a sibling folder. `docker-compose.yml` in that folder already points at these files.

## Build
```
cd /home/app/rl
docker build -f Project_RAG/deploy/Dockerfile        -t project-rag:<tag> .             # web app (builds frontend/ inside the image)
docker build -f Project_RAG/deploy/Dockerfile.worker -t ragcore-ingestion-worker:<tag> .  # upload worker
```
Inside the image the code is at `/app/Project_RAG/backend`, the built frontend at `/app/Project_RAG/frontend/dist`, and `PYTHONPATH` is
`/app/Project_RAG/backend`. Settings come from `backend/.env` through `env_file:`; they are never baked into an image.

## Run
- Web: `python -m uvicorn ragcore.web.server:app --host 0.0.0.0 --port 8600` (workdir `/app/Project_RAG/backend`).
- Worker: `python -m ingestion.worker` (workdir `/app/Project_RAG/backend`).
- Elasticsearch (keyword leg for uploaded documents) runs as the container `ragcore-es` on the project network; switch `RAGCORE_LIVE_ES=1`
  and `RAGCORE_ES_PASSWORD` in the app's and the workers' settings.

## Deploy (container swap, never an in-place copy)
1. Back up: `docker commit` the running container and keep its settings file.
2. Build the new image; start it on a temporary port with the same settings; smoke-test and run the benchmark set.
3. Stop the old container; start the new one with the same name, port, network and settings. Keep the old container stopped.
4. Do the same for the workers, then upload a small PDF and check it reaches `ready` and is searchable.

## Roll back
Start the stopped old container (or the image saved in step 1) with the same name and port. For code, check out the previous
commit of this repository.
