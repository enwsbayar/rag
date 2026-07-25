/* AcmePay odeme isleme yardimci fonksiyonlari. */

#define TRANSACTION_FEE_PERCENT 1.9
#define TRANSACTION_FEE_FIXED_CENTS 30

/* Islem tutari (cent) uzerinden AcmePay komisyonunu hesaplar. */
long calculate_transaction_fee_cents(long amount_cents) {
    double percent_fee = amount_cents * (TRANSACTION_FEE_PERCENT / 100.0);
    return (long)(percent_fee + TRANSACTION_FEE_FIXED_CENTS);
}

/* Desteklenen odeme yontemleri: credit_card, bank_transfer, qr_code. */
int is_supported_payment_method(const char *method) {
    return (strcmp(method, "credit_card") == 0) ||
           (strcmp(method, "bank_transfer") == 0) ||
           (strcmp(method, "qr_code") == 0);
}
