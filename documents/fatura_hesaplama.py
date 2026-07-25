"""AcmeBooks fatura hesaplama modulu."""

DEFAULT_VAT_RATE = 0.20


def calculate_vat(amount: float, rate: float = DEFAULT_VAT_RATE) -> float:
    """Verilen tutar uzerinden KDV miktarini hesaplar. Varsayilan oran yuzde 20."""
    return round(amount * rate, 2)


def apply_discount(amount: float, discount_percent: float) -> float:
    """Tutara yuzdesel indirim uygular."""
    return round(amount * (1 - discount_percent / 100), 2)


def generate_invoice_number(customer_id: str, sequence: int) -> str:
    """Fatura numarasi uretir: AB-<musteri_id>-<6 haneli sira no>."""
    return f"AB-{customer_id}-{sequence:06d}"
