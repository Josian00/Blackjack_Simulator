import unittest

from Entitys.Card import Card, Suit, Value
from Entitys.Deck import Deck
from Entitys.Hand import Hand


class HandDeckTests(unittest.TestCase):
    def test_hand_ace_value_adjustment(self):
        hand = Hand(1)
        hand.cards = [Card(Value.A, Suit.SPADE), Card(Value.NINE, Suit.HEART), Card(Value.A, Suit.DIAMOND)]
        self.assertEqual(hand.get_value(), 21)

    def test_hand_blackjack_detection(self):
        hand = Hand(1)
        hand.cards = [Card(Value.A, Suit.SPADE), Card(Value.K, Suit.HEART)]
        self.assertTrue(hand.is_blackjack())
        self.assertTrue(hand.is_done())

    def test_hand_busted_detection(self):
        hand = Hand(1)
        hand.cards = [Card(Value.K, Suit.SPADE), Card(Value.K, Suit.HEART), Card(Value.TWO, Suit.DIAMOND)]
        self.assertTrue(hand.is_busted())

    def test_hand_pair_detection(self):
        hand = Hand(1)
        hand.cards = [Card(Value.SEVEN, Suit.HEART), Card(Value.SEVEN, Suit.CLUB)]
        self.assertTrue(hand.has_pair())

    def test_deck_draw_and_burn(self):
        deck = Deck()
        self.assertEqual(len(deck.cards), 52)
        card = deck.draw()
        self.assertIsInstance(card, Card)
        self.assertEqual(len(deck.cards), 51)
        self.assertTrue(deck.burn())
        self.assertEqual(len(deck.cards), 50)

    def test_deck_empty_draw_error(self):
        deck = Deck()
        deck.cards = []
        with self.assertRaises(IndexError):
            deck.draw()

    def test_deck_empty_burn_error(self):
        deck = Deck()
        deck.cards = []
        with self.assertRaises(IndexError):
            deck.burn()
