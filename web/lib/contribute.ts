// Adjacent historical snapshots for this one exercise. The regular quickstart
// has its own pin. Never infer a result from whichever build is current today.
export const revisions = {
  before: "a14f50be00baae92bac6a61447821e1b1a857f26",
  after: "d1f2dc9333e5559024647481d8d61c4e7dc6a17f",
} as const;

export type Choice = "accept" | "reject";
type BookCase = {
  id: string;
  field: string;
  value: number | boolean;
  nested: boolean;
  expected: Choice;
  explanation: string;
};

export const cases: BookCase[] = [
  {
    id: "partial", field: "status_code", value: 206, nested: false,
    expected: "reject",
    explanation: "206 means partial content. Seeing both prices cannot tell you whether any orders are missing.",
  },
  {
    id: "complete", field: "status_code", value: 200, nested: false,
    expected: "accept",
    explanation: "The reply reports success and both bids are valid. Keep this case so a fix that rejects every book fails the test.",
  },
  {
    id: "failed", field: "success", value: false, nested: true,
    expected: "reject",
    explanation: "The adapter marks the book itself as failed. A reader that checks only the outer object misses this flag.",
  },
  {
    id: "empty", field: "empty_body", value: true, nested: false,
    expected: "reject",
    explanation: "The adapter reports no body, yet the object contains prices. Reject the contradiction even if the numbers look right.",
  },
];

export function replyLines(c: BookCase) {
  const field = (c.nested ? "    " : "  ") + JSON.stringify(c.field) + ": " + c.value + ",";
  return [
    "{", ...(!c.nested ? [field] : []),
    '  "orderbook_fp": {', ...(c.nested ? [field] : []),
    '    "yes_dollars": [["0.4800", "5.00"]],',
    '    "no_dollars": [["0.5000", "3.00"]]',
    "  }", "}",
  ].map(text => ({ text, highlight: text === field }));
}

// The same reviewed file is shown and downloaded for every visitor.
// No user input, URL parameters or local files enter the program.
export const filename = "test_book_reply.py";
export const pythonFile = `"""Check a fictional order book in a clean copy of the toolkit."""

import unittest
from decimal import Decimal

from kalshi_toolbox.utils.orderbook import read_book


def sample():
    return {
        "orderbook_fp": {
            "yes_dollars": [["0.4800", "5.00"]],
            "no_dollars": [["0.5000", "3.00"]],
        }
    }


class BookReplyTest(unittest.TestCase):
    def test_partial(self):
        data = sample()
        data["status_code"] = 206
        with self.assertRaises(ValueError):
            read_book(data)

    def test_complete(self):
        data = sample()
        data["status_code"] = 200
        book = read_book(data)
        self.assertEqual(book.yes, ((Decimal("0.48"), Decimal("5")),))
        self.assertEqual(book.no, ((Decimal("0.5"), Decimal("3")),))

    def test_failed(self):
        data = sample()
        data["orderbook_fp"]["success"] = False
        with self.assertRaises(ValueError):
            read_book(data)

    def test_empty(self):
        data = sample()
        data["empty_body"] = True
        with self.assertRaises(ValueError):
            read_book(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
`;
