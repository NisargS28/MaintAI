# Local deployment and operational handoff

## Start the demo

Prepare the official dataset, materialize the split, train the model, and generate explanations using the [README](../README.md). The backend mounts the resulting `artifacts/phase3` and `artifacts/phase4` folders read-only. The default Compose stack publishes the UI at `127.0.0.1:3000` and the API at `127.0.0.1:8000`. PostgreSQL lives on the internal Compose network.

```powershell
docker compose config --quiet
docker compose up --build --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:3000/api/v1/ready
```

Set `MAINTAI_WEB_PORT` or `MAINTAI_API_PORT` before launch if another local process uses a default port. The backend runs the migration, seeds a demo engineer and machines, and registers the trusted artifact before startup. The API health check confirms the database can serve requests with that registered artifact. The frontend health check follows the same-origin proxy through to the API. `docker compose down` stops the demo and preserves the named PostgreSQL volume. [Compose health and startup order](https://docs.docker.com/compose/how-tos/startup-order/)

## Back up and restore PostgreSQL

Create a database dump and copy it from the container to a location covered by your backup process. Retain the corresponding model and explanation artifacts separately.

```powershell
docker compose exec -T db pg_dump -U maintai -d maintai -Fc -f /tmp/maintai.dump
docker compose cp db:/tmp/maintai.dump artifacts/maintai.dump
```

To verify recovery, start a separate Compose project with unique host ports. Create a new `maintai_restore` database, copy the dump into that project's database container, and restore there. Check row counts, model versions, and representative saved predictions before adopting the restored database. This procedure keeps the working demo database intact.

```powershell
docker compose -p maintai-restore exec -T db createdb -U maintai maintai_restore
docker compose -p maintai-restore cp artifacts/maintai.dump db:/tmp/maintai.dump
docker compose -p maintai-restore exec -T db pg_restore -U maintai -d maintai_restore --exit-on-error /tmp/maintai.dump
docker compose -p maintai-restore exec -T db psql -U maintai -d maintai_restore -c 'SELECT count(*) FROM predictions;'
```

## Future cloud deployment

The current build uses a seeded local identity and fixed local database credentials. Its ports are intentionally published on loopback. Public deployment requires user authentication, per-machine authorization, production secrets, rate limits, and review of the browser-to-API trust boundary.

After those features are verified and deployment is approved, build the Next.js frontend on Vercel and configure `MAINTAI_API_ORIGIN` at build time. Host the API container behind Nginx and HTTPS on OCI. Restrict OCI ingress to HTTPS and administrative access from approved networks. Keep PostgreSQL private and use environment-provided credentials, persistent storage, and verified backups. Rebuild for a changed proxy origin because standalone output includes the build-time routing configuration. [Next.js standalone deployment](https://nextjs.org/docs/app/api-reference/config/next-config-js/output)

## Checks

The GitHub workflow runs locked Python and npm checks, generates the PostgreSQL migration SQL, and builds the frontend. Artifact-dependent API and browser tests use a locally generated bundle and a separately seeded database. The README describes that fuller acceptance run.
