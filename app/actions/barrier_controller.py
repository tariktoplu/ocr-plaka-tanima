class BarrierController:
    def __init__(self, enabled: bool = False, dry_run: bool = True, authorized_plates: list[str] | None = None):
        self.enabled = enabled
        self.dry_run = dry_run
        self.authorized_plates = set(authorized_plates or [])

    def is_authorized(self, plate: str) -> bool:
        return bool(plate) and plate in self.authorized_plates

    def open(self, plate: str, event_id: str) -> None:
        if not self.enabled or self.dry_run:
            print(f"BARRIER DRY-RUN: {plate} | {event_id}")
            return
        raise RuntimeError("No physical barrier adapter is configured")
