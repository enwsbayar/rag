// AcmeCRM musteri veri dogrulama yardimci fonksiyonlari.

// E-posta adresinin basit formatini dogrular.
function validateEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

// Musteri sadakat seviyesini toplam harcamaya gore belirler.
// 1000 dolarin altinda "standard", 1000-5000 arasi "gold", ustunde "platinum".
function loyaltyTier(totalSpent) {
  if (totalSpent >= 5000) return "platinum";
  if (totalSpent >= 1000) return "gold";
  return "standard";
}
