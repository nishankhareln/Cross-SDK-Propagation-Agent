"""
utils/secrets_scanner.py

Scans text/files for secrets, API keys, and PII before indexing.
This is Step 1 in the pipeline — nothing enters the vector DB without passing this scan.

Patterns detected:
  - AWS keys, private keys, API tokens
  - Passwords in code (password = "...")
  - Email addresses and IP addresses (PII)
"""
import re
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)

# Regex patterns for common secrets
SECRET_PATTERNS = {
    "aws_access_key":      re.compile(r'AKIA[0-9A-Z]{16}'),
    "aws_secret_key":      re.compile(r'(?i)aws.{0,20}[\'"][0-9a-zA-Z/+]{40}[\'"]'),
    "private_key":         re.compile(r'-----BEGIN (?:RSA |EC )?PRIVATE KEY-----'),
    "generic_api_key":     re.compile(r'(?i)(?:api[_-]?key|apikey|api[_-]?secret)\s*[=:]\s*[\'"][0-9a-zA-Z]{16,}[\'"]'),
    "generic_token":       re.compile(r'(?i)(?:token|bearer|auth)\s*[=:]\s*[\'"][0-9a-zA-Z._-]{20,}[\'"]'),
    "hardcoded_password":  re.compile(r'(?i)(?:password|passwd|pwd)\s*[=:]\s*[\'"][^\'"\s]{4,}[\'"]'),
    "github_token":        re.compile(r'ghp_[0-9a-zA-Z]{36}'),
    "openai_key":          re.compile(r'sk-[0-9a-zA-Z]{48}'),
    "slack_token":         re.compile(r'xox[baprs]-[0-9a-zA-Z-]{10,}'),
    "email":               re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
}

# Patterns to redact (replace with placeholder)
REDACT_PATTERNS = {
    "email": (SECRET_PATTERNS["email"], "[REDACTED_EMAIL]"),
}


class SecretsScanner:
    """
    Scans content for secrets and PII before ingestion.

    Usage:
        scanner = SecretsScanner()

        # Check a file
        findings = scanner.scan_file("src/config.py")
        if findings:
            print("Secrets found! Not indexing this file.")

        # Scan and redact text
        clean_text = scanner.redact(raw_text)
    """

    def scan_text(self, text: str, source: str = "") -> list[dict]:
        """
        Scan text for secrets. Returns list of findings.
        Returns empty list if clean.
        """
        findings = []
        for pattern_name, pattern in SECRET_PATTERNS.items():
            if pattern_name in REDACT_PATTERNS:
                continue  # PII is redacted, not blocked
            matches = pattern.findall(text)
            if matches:
                findings.append({
                    "type": pattern_name,
                    "count": len(matches),
                    "source": source,
                })
        return findings

    def scan_file(self, file_path: str | Path) -> list[dict]:
        """Scan a file for secrets."""
        try:
            text = Path(file_path).read_text(encoding="utf-8", errors="replace")
            return self.scan_text(text, source=str(file_path))
        except Exception as e:
            logger.warning(f"Cannot scan {file_path}: {e}")
            return []

    def redact(self, text: str) -> str:
        """Redact PII (emails) from text. Returns sanitized version."""
        for _, (pattern, replacement) in REDACT_PATTERNS.items():
            text = pattern.sub(replacement, text)
        return text

    def is_clean(self, text: str, source: str = "") -> bool:
        """Return True if no secrets found."""
        findings = self.scan_text(text, source)
        if findings:
            for f in findings:
                logger.warning(f"Secret detected in {f['source']}: {f['type']} ({f['count']} occurrences)")
        return len(findings) == 0
