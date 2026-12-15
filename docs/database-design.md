# MaintAI database design

The local MVP uses PostgreSQL 17. Alembic creates the initial schema. Run the seed command after migration to register the locally trained model and create the demonstration engineer and machines.

| Table | Responsibility |
| --- | --- |
| `users` | Seeded demo identity and unique email. |
| `machines` | Stable machine code, name, category, department, and active status. |
| `model_versions` | Version key and JSONB manifest, including the classification threshold and artifact checksum. |
| `predictions` | Foreign keys to the machine, creator, and model. Typed readings, probability and class checks, persisted UI risk level, lifecycle timestamps, and JSONB for warnings and explanation. |

The machine and creation-time index supports chronological history by machine. Storing risk and class independently preserves the display policy used at prediction time. Artifact bytes remain outside PostgreSQL, so backups should carry the model files alongside any data needed to recompute explanations. See [architecture](architecture.md) for relationships and [deployment](deployment.md) for the backup and recovery workflow.
