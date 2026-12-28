use strum::IntoEnumIterator;
use super::cards::{BriscolaCard, BriscolaFace, BriscolaSuit};

#[derive(Clone)]
pub struct BriscolaDealer {
    pub deck: Vec<BriscolaCard>,
    pub briscola: BriscolaSuit,
    /// The face-up trump card (the last card dealt), remembered after it is drawn.
    pub briscola_spy: BriscolaCard,
}

impl Default for BriscolaDealer {
    fn default() -> Self {
        Self::new()
    }
}

impl BriscolaDealer {
    pub fn new() -> Self {
        // instantiate a new ordered deck
        let mut deck = vec![];
        for s in BriscolaSuit::iter() {
            for f in BriscolaFace::iter() {
                deck.push(BriscolaCard::new(f, s));
            }
        }
        // shuffle and set briscola
        crate::rng::shuffle(&mut deck);
        mark_trumps(&mut deck);
        Self::from_deck(deck)
    }

    /// The deck with these cards (`BriscolaCard::id`) in order, trump cards marked.
    pub fn deck_from_ids(ids: &[u8]) -> Vec<BriscolaCard> {
        let mut deck: Vec<BriscolaCard> = ids.iter().map(|&id| super::record::card_from_raw(id)).collect();
        mark_trumps(&mut deck);
        deck
    }

    pub fn shuffle(&mut self) {
        crate::rng::shuffle(&mut self.deck);
    }

    pub fn from_deck(deck: Vec<BriscolaCard>) -> Self {
        let briscola = deck[0].suit;
        Self { briscola_spy: deck[0], deck, briscola }
    }

    pub fn deal(&mut self) -> BriscolaCard {
        self.deck.pop().expect("No cards left to deal.")
    }

}


/// Marks the trump suit (the suit of the first card, the last one dealt).
fn mark_trumps(deck: &mut [BriscolaCard]) {
    let briscola = deck[0].suit;
    for card in deck.iter_mut().filter(|c| c.suit == briscola) {
        card.set_briscola();
        card.rank += 100;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dealer() {
        let dealer = BriscolaDealer::new();

        assert!(dealer.deck.len() == 40);
        assert!(dealer.briscola == dealer.deck[0].suit);

        for card in dealer.deck {
            if card.suit == dealer.briscola { assert!(card.rank >= 100); }
            else { assert!(card.rank < 100); }
        }
    }

    #[test]
    fn test_shuffle() {
        let mut dealer = BriscolaDealer::new();
        dealer.shuffle();

        assert!(dealer.deck.len() == 40);

        for card in dealer.deck {
            if card.suit == dealer.briscola { assert!(card.rank >= 100); }
            else { assert!(card.rank < 100); }
        }
    }

    #[test]
    fn test_deal() {
        let mut dealer = BriscolaDealer::new();

        for _i in 0..40 {
            let last_card = *dealer.deck.last().unwrap();
            let dealt_card = dealer.deal();
            assert_eq!(last_card, dealt_card);
        }
    }

}