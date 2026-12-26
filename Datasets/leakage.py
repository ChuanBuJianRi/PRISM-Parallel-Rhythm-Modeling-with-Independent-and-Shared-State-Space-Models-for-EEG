"""Fail-closed manifest and checkpoint leakage audits.

Dataset-specific readers remain intentionally absent.  Every future real
dataset must attach a :class:`LeakageAuditCertificate` produced here; training
entry points reject unaudited datasets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


TRAIN_PARTITIONS = frozenset({"pretrain_train", "downstream_train"})
VALIDATION_PARTITIONS = frozenset(
    {"pretrain_validation", "downstream_validation"}
)
TEST_PARTITIONS = frozenset({"downstream_test"})
KNOWN_PARTITIONS = TRAIN_PARTITIONS | VALIDATION_PARTITIONS | TEST_PARTITIONS

PROHIBITED_PRETRAIN_FIELDS = frozenset(
    {
        "target",
        "targets",
        "label",
        "labels",
        "class_id",
        "class_label",
        "task_target",
        "task_id",
        "diagnosis",
        "phenotype",
        "y",
    }
)
PROHIBITED_PRETRAIN_KEY_FRAGMENTS = (
    "label",
    "target",
    "diagnos",
    "phenotype",
    "outcome",
    "annotation",
    "sleep_stage",
    "seizure_class",
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_ID_FIELDS = (
    "dataset_id",
    "subject_id",
    "recording_id",
    "canonical_subject_id",
    "canonical_recording_id",
)


class LeakageAuditError(ValueError):
    """Raised when a manifest or checkpoint violates an evaluation boundary."""


def _required_text(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LeakageAuditError(f"manifest field {field!r} must be non-empty")
    return value.strip()


def _private_hash(namespace: str, value: str) -> str:
    return sha256(f"{namespace}\0{value}".encode("utf-8")).hexdigest()


def hash_manifest_identity(kind: str, value: str) -> str:
    """Hash a runtime provenance ID exactly as the audit certificate does."""

    if kind not in {"subject", "recording"}:
        raise ValueError("identity kind must be subject or recording")
    if not isinstance(value, str) or not value.strip():
        raise LeakageAuditError("runtime provenance identity must be non-empty")
    return _private_hash(kind, value.strip())


def _normalize_sha256(value: Any, *, field: str = "content_checksum") -> str:
    if not isinstance(value, str):
        raise LeakageAuditError(f"{field} must be a SHA-256 hex string")
    normalized = value.strip().lower()
    if normalized.startswith("sha256:"):
        normalized = normalized.removeprefix("sha256:")
    if SHA256_PATTERN.fullmatch(normalized) is None:
        raise LeakageAuditError(
            f"{field} must contain exactly 64 hexadecimal SHA-256 characters"
        )
    return normalized


def hash_manifest_row_identity(
    canonical_subject_id: str,
    canonical_recording_id: str,
    content_checksum: str,
) -> str:
    """Bind all runtime identity fields to the same audited manifest row."""

    subject = _required_text(
        {"value": canonical_subject_id},
        "value",
    )
    recording = _required_text(
        {"value": canonical_recording_id},
        "value",
    )
    checksum = _normalize_sha256(content_checksum)
    return _private_hash(
        "row",
        _canonical_json([subject, recording, checksum]),
    )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _verified_relative_file(
    root: Path,
    raw_path: Any,
    expected_checksum: Any,
    *,
    field: str,
) -> None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise LeakageAuditError(f"{field} must be a non-empty relative path")
    relative = Path(raw_path.strip())
    if relative.is_absolute():
        raise LeakageAuditError(f"{field} must be relative to dataset_root")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise LeakageAuditError(f"{field} escapes dataset_root") from error
    if not resolved.is_file():
        raise LeakageAuditError(f"{field} does not identify a readable file")
    expected = _normalize_sha256(
        expected_checksum,
        field=f"{field} checksum",
    )
    if _sha256_file(resolved) != expected:
        raise LeakageAuditError(f"{field} SHA-256 does not match file bytes")


def _prohibited_pretrain_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key).lower()
            if (
                key in PROHIBITED_PRETRAIN_FIELDS
                or any(fragment in key for fragment in PROHIBITED_PRETRAIN_KEY_FRAGMENTS)
            ):
                found.add(key)
            found.update(_prohibited_pretrain_keys(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_prohibited_pretrain_keys(child))
    return found


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


@dataclass(frozen=True)
class LeakageAuditCertificate:
    """Serializable proof that named manifest partitions passed the audit."""

    fingerprint: str
    split_unit: str
    content_checksums_required: bool
    content_files_verified: bool
    partitions: tuple[str, ...]
    counts: Mapping[str, int]
    subject_hashes: Mapping[str, tuple[str, ...]]
    recording_hashes: Mapping[str, tuple[str, ...]]
    content_checksums: Mapping[str, tuple[str, ...]]
    row_hashes: Mapping[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_disjoint(
    values: Mapping[str, set[str]],
    first: str,
    second: str,
    *,
    kind: str,
) -> None:
    overlap = values.get(first, set()) & values.get(second, set())
    if overlap:
        raise LeakageAuditError(
            f"{kind} leakage between {first!r} and {second!r}: "
            f"{len(overlap)} overlapping identities"
        )


def audit_manifest_partitions(
    partitions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split_unit: str = "subject",
    require_content_checksums: bool = True,
    dataset_root: str | Path | None = None,
    verify_content_files: bool = False,
) -> LeakageAuditCertificate:
    """Audit one immutable recording-level index spanning all experiment splits.

    Expected partition names are ``pretrain_train``, ``pretrain_validation``,
    ``downstream_train``, ``downstream_validation`` and ``downstream_test``.
    A project may omit unused partitions, but a downstream certificate is
    required to include all three downstream partitions by the entry point.
    """

    if split_unit not in {"subject", "recording"}:
        raise LeakageAuditError("split_unit must be 'subject' or 'recording'")
    if not partitions:
        raise LeakageAuditError("at least one manifest partition is required")
    unknown = set(partitions) - KNOWN_PARTITIONS
    if unknown:
        raise LeakageAuditError(
            "unknown manifest partitions: " + ", ".join(sorted(unknown))
        )
    if verify_content_files and not require_content_checksums:
        raise LeakageAuditError(
            "file verification requires content checksums"
        )
    verification_root = None
    if verify_content_files:
        if dataset_root is None:
            raise LeakageAuditError(
                "dataset_root is required when verify_content_files=True"
            )
        verification_root = Path(dataset_root).expanduser().resolve()
        if not verification_root.is_dir():
            raise LeakageAuditError("dataset_root must be an existing directory")

    normalized: dict[str, list[dict[str, Any]]] = {}
    subjects: dict[str, set[str]] = {}
    recordings: dict[str, set[str]] = {}
    checksums: dict[str, set[str]] = {}
    rows: dict[str, set[str]] = {}
    recording_owner: dict[str, str] = {}
    checksum_owner: dict[str, str] = {}
    stats_artifacts: dict[str, tuple[str, str]] = {}

    for partition, records in partitions.items():
        normalized[partition] = []
        subjects[partition] = set()
        recordings[partition] = set()
        checksums[partition] = set()
        rows[partition] = set()
        for raw_record in records:
            if not isinstance(raw_record, Mapping):
                raise LeakageAuditError("every manifest row must be a mapping")
            record = dict(raw_record)
            for field in REQUIRED_ID_FIELDS:
                _required_text(record, field)
            declared_split = _required_text(record, "split")
            if declared_split != partition:
                raise LeakageAuditError(
                    f"row declares split {declared_split!r} but was indexed "
                    f"under {partition!r}"
                )

            if partition.startswith("pretrain"):
                leaked = _prohibited_pretrain_keys(record)
                if leaked:
                    raise LeakageAuditError(
                        "pretraining manifest contains answer fields: "
                        + ", ".join(sorted(leaked))
                    )
            channel_names = record.get("channel_names")
            if channel_names is not None:
                if (
                    isinstance(channel_names, (str, bytes))
                    or not isinstance(channel_names, (list, tuple))
                ):
                    raise LeakageAuditError(
                        "channel_names must be a sequence of channel labels"
                    )
                answer_channels = [
                    str(name)
                    for name in channel_names
                    if any(
                        token in str(name).lower()
                        for token in (
                            "annotation",
                            "marker",
                            "event",
                            "label",
                            "target",
                            "sleep stage",
                        )
                    )
                ]
                if answer_channels:
                    raise LeakageAuditError(
                        "answer/annotation channels cannot be model input: "
                        + ", ".join(answer_channels)
                    )

            subject = _required_text(record, "canonical_subject_id")
            recording = _required_text(record, "canonical_recording_id")
            checksum_value = record.get("content_checksum")
            if require_content_checksums:
                checksum_value = _normalize_sha256(
                    _required_text(record, "content_checksum")
                )
            elif checksum_value is not None:
                checksum_value = _normalize_sha256(checksum_value)

            if verify_content_files:
                assert verification_root is not None
                _verified_relative_file(
                    verification_root,
                    record.get("signal_path"),
                    checksum_value,
                    field="signal_path",
                )

            subject_hash = hash_manifest_identity("subject", subject)
            recording_hash = hash_manifest_identity("recording", recording)
            subjects[partition].add(subject_hash)
            recordings[partition].add(recording_hash)

            previous = recording_owner.get(recording_hash)
            if previous is not None:
                raise LeakageAuditError(
                    f"recording {recording!r} is repeated in {previous!r} "
                    f"and {partition!r}; manifests must contain one row per recording"
                )
            recording_owner[recording_hash] = partition

            if checksum_value:
                checksum = str(checksum_value).lower()
                previous = checksum_owner.get(checksum)
                if previous is not None:
                    raise LeakageAuditError(
                        "identical recording content appears more than once "
                        f"({previous!r}, {partition!r})"
                    )
                checksum_owner[checksum] = partition
                checksums[partition].add(checksum)
                rows[partition].add(
                    hash_manifest_row_identity(subject, recording, checksum)
                )

            stats_path = record.get("normalization_stats_path") or record.get(
                "preprocessing_stats_path"
            )
            if stats_path:
                fit_partition = _required_text(
                    record, "preprocessing_fit_partition"
                )
                stats_checksum = _normalize_sha256(
                    _required_text(record, "preprocessing_stats_checksum"),
                    field="preprocessing_stats_checksum",
                )
                if fit_partition not in TRAIN_PARTITIONS:
                    raise LeakageAuditError(
                        "normalization/preprocessing statistics must be fitted "
                        "only on a declared training partition"
                    )
                if fit_partition not in partitions:
                    raise LeakageAuditError(
                        "preprocessing_fit_partition must be present in the "
                        "same audited manifest"
                    )
                stats_key = str(stats_path).strip()
                previous_stats = stats_artifacts.get(stats_key)
                signature = (stats_checksum, fit_partition)
                if previous_stats is not None and previous_stats != signature:
                    raise LeakageAuditError(
                        "one preprocessing artifact path cannot declare "
                        "different checksums or fit partitions"
                    )
                stats_artifacts[stats_key] = signature
                if verify_content_files:
                    assert verification_root is not None
                    _verified_relative_file(
                        verification_root,
                        stats_key,
                        stats_checksum,
                        field="preprocessing_stats_path",
                    )
            record["canonical_subject_id"] = subject
            record["canonical_recording_id"] = recording
            if checksum_value:
                record["content_checksum"] = checksum_value
            record["split"] = declared_split
            normalized[partition].append(record)

    downstream = (
        "downstream_train",
        "downstream_validation",
        "downstream_test",
    )
    if split_unit == "subject":
        for index, first in enumerate(downstream):
            for second in downstream[index + 1 :]:
                _assert_disjoint(subjects, first, second, kind="subject")

    _assert_disjoint(
        subjects,
        "pretrain_train",
        "pretrain_validation",
        kind="subject",
    )
    # Benchmark validation/test identities are never allowed in foundation
    # pretraining, even without labels.
    for pretrain in ("pretrain_train", "pretrain_validation"):
        for held_out in ("downstream_validation", "downstream_test"):
            _assert_disjoint(subjects, pretrain, held_out, kind="subject")

    canonical_payload = {
        name: sorted(
            normalized[name],
            key=lambda row: (
                row["canonical_subject_id"],
                row["canonical_recording_id"],
            ),
        )
        for name in sorted(normalized)
    }
    fingerprint = sha256(
        _canonical_json(canonical_payload).encode("utf-8")
    ).hexdigest()
    return LeakageAuditCertificate(
        fingerprint=fingerprint,
        split_unit=split_unit,
        content_checksums_required=require_content_checksums,
        content_files_verified=verify_content_files,
        partitions=tuple(sorted(normalized)),
        counts={name: len(rows) for name, rows in normalized.items()},
        subject_hashes={
            name: tuple(sorted(values)) for name, values in subjects.items()
        },
        recording_hashes={
            name: tuple(sorted(values)) for name, values in recordings.items()
        },
        content_checksums={
            name: tuple(sorted(values)) for name, values in checksums.items()
        },
        row_hashes={
            name: tuple(sorted(values)) for name, values in rows.items()
        },
    )


def _validated_unique_sequence(
    value: Any,
    *,
    name: str,
    digest: bool = False,
    checksum: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise LeakageAuditError(f"{name} must be a sequence")
    normalized: list[str] = []
    for item in value:
        if checksum:
            text = _normalize_sha256(item, field=name)
            if not isinstance(item, str) or item.strip() != text:
                raise LeakageAuditError(
                    f"{name} must use canonical lowercase SHA-256 text"
                )
        else:
            if not isinstance(item, str) or not item.strip():
                raise LeakageAuditError(f"{name} contains an invalid value")
            text = item.strip().lower() if digest else item.strip()
            if digest and SHA256_PATTERN.fullmatch(text) is None:
                raise LeakageAuditError(
                    f"{name} must contain SHA-256-shaped private hashes"
                )
            if digest and item.strip() != text:
                raise LeakageAuditError(
                    f"{name} must use canonical lowercase hashes"
                )
        normalized.append(text)
    if len(set(normalized)) != len(normalized):
        raise LeakageAuditError(f"{name} contains duplicate values")
    return tuple(normalized)


def validate_audit_provenance(
    provenance: Mapping[str, Any] | LeakageAuditCertificate | None,
    *,
    require_consumed_partitions: bool = False,
) -> Mapping[str, Any]:
    """Validate serialized audit/checkpoint provenance without permissive defaults."""

    if isinstance(provenance, LeakageAuditCertificate):
        value: Mapping[str, Any] = provenance.to_dict()
    elif isinstance(provenance, Mapping):
        value = provenance
    else:
        raise LeakageAuditError("audit provenance must be a non-empty mapping")

    required_fields = {
        "fingerprint",
        "split_unit",
        "content_checksums_required",
        "content_files_verified",
        "partitions",
        "counts",
        "subject_hashes",
        "recording_hashes",
        "content_checksums",
        "row_hashes",
    }
    allowed_fields = required_fields | {"consumed_partitions"}
    missing = required_fields - set(value)
    unknown = set(value) - allowed_fields
    if missing:
        raise LeakageAuditError(
            "audit provenance is missing fields: " + ", ".join(sorted(missing))
        )
    if unknown:
        raise LeakageAuditError(
            "audit provenance has unknown fields: "
            + ", ".join(sorted(str(item) for item in unknown))
        )

    fingerprint_raw = value["fingerprint"]
    fingerprint = str(fingerprint_raw).strip().lower()
    if SHA256_PATTERN.fullmatch(fingerprint) is None:
        raise LeakageAuditError("audit fingerprint must be a SHA-256 hex digest")
    if not isinstance(fingerprint_raw, str) or fingerprint_raw.strip() != fingerprint:
        raise LeakageAuditError(
            "audit fingerprint must use canonical lowercase SHA-256 text"
        )
    if value["split_unit"] not in {"subject", "recording"}:
        raise LeakageAuditError("audit split_unit is invalid")
    for name in ("content_checksums_required", "content_files_verified"):
        if type(value[name]) is not bool:
            raise LeakageAuditError(f"audit field {name} must be boolean")
    if value["content_files_verified"] and not value["content_checksums_required"]:
        raise LeakageAuditError(
            "verified files require content_checksums_required=True"
        )

    partitions = _validated_unique_sequence(
        value["partitions"],
        name="audit partitions",
    )
    if not partitions:
        raise LeakageAuditError("audit partitions cannot be empty")
    if set(partitions) - KNOWN_PARTITIONS:
        raise LeakageAuditError("audit provenance contains an unknown partition")
    partition_set = set(partitions)

    mapping_names = (
        "counts",
        "subject_hashes",
        "recording_hashes",
        "content_checksums",
        "row_hashes",
    )
    for name in mapping_names:
        if not isinstance(value[name], Mapping):
            raise LeakageAuditError(f"audit field {name} must be a mapping")
        if set(value[name]) != partition_set:
            raise LeakageAuditError(
                f"audit field {name} must have exactly the certified partitions"
            )

    for partition in partitions:
        count = value["counts"][partition]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise LeakageAuditError("audit partition counts must be non-negative integers")
        subject_values = _validated_unique_sequence(
            value["subject_hashes"][partition],
            name=f"{partition} subject_hashes",
            digest=True,
        )
        recording_values = _validated_unique_sequence(
            value["recording_hashes"][partition],
            name=f"{partition} recording_hashes",
            digest=True,
        )
        checksum_values = _validated_unique_sequence(
            value["content_checksums"][partition],
            name=f"{partition} content_checksums",
            checksum=True,
        )
        row_values = _validated_unique_sequence(
            value["row_hashes"][partition],
            name=f"{partition} row_hashes",
            digest=True,
        )
        if len(recording_values) != count:
            raise LeakageAuditError(
                f"{partition} recording hash count does not match row count"
            )
        if count > 0 and not subject_values:
            raise LeakageAuditError(
                f"{partition} has rows but no canonical subjects"
            )
        if len(subject_values) > count:
            raise LeakageAuditError(
                f"{partition} has more subjects than recordings"
            )
        if value["content_checksums_required"]:
            if len(checksum_values) != count or len(row_values) != count:
                raise LeakageAuditError(
                    f"{partition} requires one checksum and row hash per recording"
                )
        elif len(checksum_values) != len(row_values):
            raise LeakageAuditError(
                f"{partition} checksum and row-hash counts disagree"
            )

    consumed_raw = value.get("consumed_partitions")
    if consumed_raw is None:
        if require_consumed_partitions:
            raise LeakageAuditError(
                "checkpoint provenance must declare consumed_partitions"
            )
    else:
        consumed = _validated_unique_sequence(
            consumed_raw,
            name="consumed_partitions",
        )
        if not consumed:
            raise LeakageAuditError("consumed_partitions cannot be empty")
        if set(consumed) - partition_set:
            raise LeakageAuditError(
                "consumed_partitions must be a subset of certified partitions"
            )
        if any(value["counts"][partition] <= 0 for partition in consumed):
            raise LeakageAuditError(
                "every consumed partition must contain at least one recording"
            )
    return value


def require_dataset_audit(
    dataset: Any,
    *,
    expected_partition: str,
    required_partitions: Sequence[str] = (),
) -> LeakageAuditCertificate:
    """Reject a real dataset unless its adapter exposes a valid certificate."""

    certificate = getattr(dataset, "leakage_audit_certificate", None)
    if not isinstance(certificate, LeakageAuditCertificate):
        raise LeakageAuditError(
            "real datasets must expose leakage_audit_certificate created by "
            "audit_manifest_partitions()"
        )
    validate_audit_provenance(
        certificate,
        require_consumed_partitions=False,
    )
    present = set(certificate.partitions)
    required = {expected_partition, *required_partitions}
    missing = required - present
    if missing:
        raise LeakageAuditError(
            "audit certificate is missing partitions: "
            + ", ".join(sorted(missing))
        )
    empty = {
        partition
        for partition in required
        if certificate.counts.get(partition, 0) <= 0
    }
    if empty:
        raise LeakageAuditError(
            "audited partitions are empty: " + ", ".join(sorted(empty))
        )
    return certificate


def assert_checkpoint_disjoint_from_downstream_holdouts(
    checkpoint_provenance: Mapping[str, Any] | None,
    downstream_certificate: LeakageAuditCertificate,
) -> None:
    """Ensure consumed checkpoint data exclude validation and test identities."""

    validated = validate_audit_provenance(
        checkpoint_provenance,
        require_consumed_partitions=True,
    )
    validate_audit_provenance(
        downstream_certificate,
        require_consumed_partitions=False,
    )
    required_holdouts = {"downstream_validation", "downstream_test"}
    missing = required_holdouts - set(downstream_certificate.partitions)
    if missing:
        raise LeakageAuditError(
            "downstream certificate is missing holdouts: "
            + ", ".join(sorted(missing))
        )

    consumed_subjects: set[str] = set()
    consumed_recordings: set[str] = set()
    consumed_checksums: set[str] = set()
    consumed_rows: set[str] = set()
    for partition in validated["consumed_partitions"]:
        consumed_subjects.update(validated["subject_hashes"][partition])
        consumed_recordings.update(validated["recording_hashes"][partition])
        consumed_checksums.update(validated["content_checksums"][partition])
        consumed_rows.update(validated["row_hashes"][partition])

    for holdout in sorted(required_holdouts):
        if consumed_subjects & set(
            downstream_certificate.subject_hashes.get(holdout, ())
        ):
            raise LeakageAuditError(
                f"checkpoint consumed {holdout} subjects"
            )
        if consumed_recordings & set(
            downstream_certificate.recording_hashes.get(holdout, ())
        ):
            raise LeakageAuditError(
                f"checkpoint consumed {holdout} recordings"
            )
        if consumed_checksums & set(
            downstream_certificate.content_checksums.get(holdout, ())
        ):
            raise LeakageAuditError(
                f"checkpoint consumed {holdout} file content"
            )
        if consumed_rows & set(
            downstream_certificate.row_hashes.get(holdout, ())
        ):
            raise LeakageAuditError(
                f"checkpoint consumed {holdout} manifest rows"
            )


def assert_checkpoint_disjoint_from_downstream_test(
    checkpoint_provenance: Mapping[str, Any] | None,
    downstream_certificate: LeakageAuditCertificate,
) -> None:
    """Backward-compatible alias; both validation and test are now checked."""

    assert_checkpoint_disjoint_from_downstream_holdouts(
        checkpoint_provenance,
        downstream_certificate,
    )
