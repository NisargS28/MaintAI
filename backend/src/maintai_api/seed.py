"""Register the trusted model and local demonstration records."""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from maintai_api.config import Settings
from maintai_api.database import Machine, ModelVersion, User
from maintai_api.main import DEMO_EMAIL
from maintai_ml.bundle import ModelBundle

MACHINES = (
    ("MILL-01", "Milling center 01", "CNC mill", "Machining"),
    ("MILL-02", "Milling center 02", "CNC mill", "Machining"),
    ("LATHE-01", "Turning center 01", "CNC lathe", "Prototype shop"),
)


def seed_demo(session: Session, bundle: ModelBundle) -> None:
    if session.scalar(select(User.id).where(User.email == DEMO_EMAIL)) is None:
        session.add(User(email=DEMO_EMAIL, full_name="Local Demo Engineer"))
    version = bundle.manifest["model_version"]
    registered = session.get(ModelVersion, version)
    if registered is None:
        session.add(ModelVersion(version=version, manifest=bundle.manifest))
    elif registered.manifest["artifact_sha256"] != bundle.manifest["artifact_sha256"]:
        raise ValueError(f"Existing model version {version} has a different artifact checksum.")
    for code, name, category, department in MACHINES:
        if session.scalar(select(Machine.id).where(Machine.machine_code == code)) is None:
            session.add(
                Machine(machine_code=code, name=name, category=category, department=department)
            )
    session.commit()


def main() -> None:
    settings = Settings.from_environment()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            seed_demo(session, ModelBundle.load(settings.model_dir))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
