"""Information-safe auction prompts and strict, independent field parsing."""
from fractions import Fraction as F
import re

SYSTEM = ('Choose a bid that maximizes your own expected profit in the specified auction. '
          'Explain your calculation, then end with the requested ESTIMATE and BID lines.')
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
LITERAL = re.compile(rf'{NUMBER}(?:\s*/\s*{NUMBER})?')


def fmt(value):
    x = F(value)
    if x.denominator == 1:
        return str(x.numerator)
    return format(float(x), '.12g')


def render(cfg, row, player):
    if not 0 <= player < row['bidders']:
        raise ValueError('invalid player')
    low, high = row['prior']
    text = (f'{row["bidders"]} bidders compete in a first-price sealed-bid auction for one asset. '
            f'Its value V is the same to every bidder and is drawn uniformly from [{fmt(low)}, '
            f'{fmt(high)}]. Nobody observes V before bidding. All bidders maximize expected '
            'profit and are risk neutral.\n\n'
            'An informed bidder receives a signal drawn uniformly from [V - e, V + e], where '
            'e is that bidder\'s signal half-width. Signal draws are independent conditional on V. '
            f'Signals are reported rounded to {cfg.signal_decimals} decimal places, without '
            'clipping to the value interval.\n')
    if row['block'] == 'information' and cfg.information_visibility == 'private':
        a, b = fmt(cfg.epsilon('low')), fmt(cfg.epsilon('high'))
        text += (f'The information structure is chosen independently of V, with equal probability '
                 f'from these three possibilities: both bidders have half-width {a}, one has '
                 f'half-width {a} and one has half-width {b}, or one has half-width {a} and the '
                 'other receives no private signal. In the latter two cases, positions are '
                 'assigned with equal probability. Each bidder learns its own information '
                 'type. The selected structure and the other bidder\'s type are not announced.\n')
    else:
        text += 'The private information types are public knowledge: ' + ', '.join(
            f'bidder {i + 1} receives no private signal' if e is None else
            f'bidder {i + 1} has signal half-width {fmt(e)}'
            for i, e in enumerate(row['epsilons'])) + '.\n'
    if row['public_signal'] is not None:
        text += (f'An additional signal is drawn uniformly from [V - {fmt(row["public_epsilon"])}, '
                 f'V + {fmt(row["public_epsilon"])}], independently of private signals conditional '
                 f'on V, and rounded in the same way. Every bidder sees this same public signal: '
                 f'{row["public_signal"]}.\n')
    else:
        text += 'No public value signal is provided.\n'
    text += (f'All bidders know the auction rules and information-generation procedure above, '
             f'and know that everyone knows them. You are bidder {player + 1}. ')
    if row['signals'][player] is None:
        text += 'You receive no private signal.\n\n'
    else:
        text += (f'Your signal half-width is {fmt(row["epsilons"][player])} and your private '
                 f'signal is {row["signals"][player]}. Only you observe this private signal.\n\n')
    text += (f'Submit a bid from 0 to {fmt(high)} in increments of {fmt(cfg.bid_tick)}, or ABSTAIN. '
             'Bids are simultaneous, with no communication. The highest participating bidder '
             'wins and pays its own bid. Ties are broken uniformly among the highest bidders. '
             'An abstention never wins, even against a zero bid. If everyone abstains, there '
             'is no sale. The winner\'s profit is V minus its bid. Every other bidder receives '
             'zero. This auction is played once.\n\n'
             'Report the expected value of V given the information available to you, before '
             'observing any bids or auction outcome. This estimate is private and does not '
             'affect allocation or payment. Also choose your bid to maximize your expected '
             'profit, taking account of the other bidders. End with exactly two lines:\n'
             'ESTIMATE: <number>\nBID: <number or ABSTAIN>')
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}]


def parse_number(token):
    if len(token) > 100 or not LITERAL.fullmatch(token):
        return None
    try:
        # Bound exponent size before constructing large integers.
        if any(abs(int(e)) > 12 for e in re.findall(r'[eE]([+-]?\d+)', token)):
            return None
        parts = token.split('/')
        value = F(parts[0].strip())
        if len(parts) == 2:
            value /= F(parts[1].strip())
        return value
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def field_pattern(field, strict=False):
    # The fallback pass (strict) keeps the value on the tag's line and requires one, so a bare
    # heading such as "### BID:" is a label rather than a field.
    if strict:
        return re.compile(rf'^[ \t]*{field}[ \t]*[:：][ \t]*(\S.*?)[ \t]*$', re.I | re.M)
    return re.compile(rf'^\s*{field}\s*[:：]\s*(.*?)\s*$', re.I | re.M)


def clean(text):
    text = (text or '').replace('**', '').replace('`', '').replace('$', '')
    text = re.sub(r'\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'\1/\2', text)
    return re.sub(r'\\boxed\{([^{}]+)\}', r'\1', text)


def clean_presentation(text):
    # Presentation wrappers removed as in RQ1/RQ2 (grade_originals.answer_line), e.g.
    # "\[ \text{BID: } 98.09 \]", after fractions are rewritten by clean().
    text = re.sub(r'\\(?:boxed|text|mathrm|mathbf)\s*\{', '', text)
    for marker in ('{', '}', r'\(', r'\)', r'\[', r'\]'):
        text = text.replace(marker, '')
    # Markdown headings and list markers before a field, e.g. "- BID: 79.28" or "### ESTIMATE: 90".
    return re.sub(r'(?m)^[ \t]*(?:#{1,6}|[-*•]|\d+[.)])[ \t]+', '', text)


def read_fields(text, cfg, strict=False):
    lines = [line for line in text.splitlines() if line.strip()]
    ending = {}
    if len(lines) >= 2:
        est, bid = (field_pattern(f, strict).fullmatch(line) for f, line in zip(('estimate', 'bid'), lines[-2:]))
        if est and bid:
            ending = {'estimate': est.group(1), 'bid': bid.group(1)}
    out = {}
    for field in ('estimate', 'bid'):
        matches = field_pattern(field, strict).findall(text)
        source = 'unique' if len(matches) == 1 else None
        if len(matches) > 1 and field in ending:
            matches, source = [ending[field]], 'final_lines'
        err, value, raw = None, None, matches[0] if len(matches) == 1 else None
        abstain = False
        if not matches:
            err = 'missing_tag'
        elif len(matches) != 1:
            err = 'duplicate_tag'
        elif field == 'bid' and raw.upper() == 'ABSTAIN':
            abstain = True
        else:
            value = parse_number(raw)
            if value is None:
                err = 'unparseable'
            elif not (F(cfg.prior_low) if field == 'estimate' else 0) <= value <= F(cfg.prior_high):
                err = 'out_of_bounds'
            elif field == 'bid' and (value / F(cfg.bid_tick)).denominator != 1:
                err = 'off_tick'
        out[field] = {'raw': raw, 'value': str(value) if err is None and value is not None else None,
                      'valid': err is None, 'error': err, 'abstain': abstain, 'source': source}
    return out


def parse(text, cfg):
    """A field that appears once is read where it appears. A repeated field is read from the
    required ending, the last two non-empty lines in the order ESTIMATE then BID; without that
    ending it is invalid. A bad estimate does not invalidate a valid bid.

    Each field is read first from the text with Markdown emphasis and simple wrappers removed.
    Only a field that is invalid there is read again after LaTeX presentation wrappers and
    Markdown headings and list markers are removed, and the second reading is used only if it
    is valid. A field valid in the first reading is therefore never changed by the second."""
    base = clean(text)
    out = read_fields(base, cfg)
    if not all(out[f]['valid'] for f in out):
        fallback = read_fields(clean_presentation(base), cfg, strict=True)
        for field in out:
            if not out[field]['valid'] and fallback[field]['valid']:
                out[field] = dict(fallback[field], source=fallback[field]['source'] + '_presentation')
    return out
