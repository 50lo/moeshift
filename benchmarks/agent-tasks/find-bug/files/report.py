#!/usr/bin/env python3
"""Summarise a CSV file of sales by day, month, quarter, customer, region or product.

The input needs the columns date, customer, region, product, quantity and
price. Amounts are kept in cents so that sums stay exact.
"""

import argparse
import csv
import datetime
import re
import sys

COLUMNS = ('date', 'customer', 'region', 'product', 'quantity', 'price')
PRICE = re.compile(r'^(-?)(\d+)(?:\.(\d{1,2}))?$')
REGIONS = {
    'n': 'North',
    'north': 'North',
    's': 'South',
    'south': 'South',
    'e': 'East',
    'east': 'East',
    'w': 'West',
    'west': 'West',
}


class InputError(Exception):
    """A row that cannot be used, with its line number."""

    def __init__(self, line, message):
        super().__init__(f'line {line}: {message}')
        self.line = line


class Sale:
    """One validated row."""

    __slots__ = ('date', 'customer', 'region', 'product', 'quantity', 'cents')

    def __init__(self, date, customer, region, product, quantity, cents):
        self.date = date
        self.customer = customer
        self.region = region
        self.product = product
        self.quantity = quantity
        self.cents = cents

    @property
    def total(self):
        return self.quantity * self.cents

    @property
    def refund(self):
        return self.quantity < 0


# Parsing


def parse_date(text):
    """Accept 2025-03-31 and 31/03/2025."""
    text = text.strip()
    for pattern in ('%Y-%m-%d', '%d/%m/%Y'):
        try:
            return datetime.datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f'bad date {text!r}')


def parse_price(text):
    """Turn a decimal string into cents without going through a float."""
    match = PRICE.match(text.strip())
    if not match:
        raise ValueError(f'bad price {text!r}')
    sign, whole, fraction = match.groups()
    cents = int(whole) * 100 + int((fraction or '').ljust(2, '0'))
    return -cents if sign else cents


def parse_quantity(text):
    """Accept a nonzero integer. Refunds are negative."""
    try:
        quantity = int(text)
    except ValueError:
        raise ValueError(f'bad quantity {text!r}') from None
    if quantity == 0:
        raise ValueError('quantity must not be zero')
    return quantity


def parse_region(text):
    key = text.strip().lower()
    if key not in REGIONS:
        raise ValueError(f'unknown region {text!r}')
    return REGIONS[key]


def parse_name(text, what):
    name = ' '.join(text.split())
    if not name:
        raise ValueError(f'empty {what}')
    return name


def read_sales(source):
    """Yield a Sale for each row of an open CSV file."""
    reader = csv.DictReader(source)
    missing = [name for name in COLUMNS if name not in (reader.fieldnames or ())]
    if missing:
        raise InputError(1, 'missing columns: ' + ', '.join(missing))
    for row in reader:
        try:
            yield Sale(
                parse_date(row['date']),
                parse_name(row['customer'], 'customer'),
                parse_region(row['region']),
                parse_name(row['product'], 'product'),
                parse_quantity(row['quantity']),
                parse_price(row['price']),
            )
        except (ValueError, AttributeError, TypeError) as error:
            raise InputError(reader.line_num, error) from None


# Filtering


def between(sales, first=None, last=None):
    """Keep the sales from first to last, both included."""
    for sale in sales:
        if first is not None and sale.date < first:
            continue
        if last is not None and sale.date > last:
            continue
        yield sale


def without_refunds(sales):
    return (sale for sale in sales if not sale.refund)


# Grouping


def by_day(sale):
    return sale.date.isoformat()


def by_month(sale):
    return f'{sale.date.year}-{sale.date.month:02d}'


def by_quarter(sale):
    return f'{sale.date.year} Q{sale.date.month // 3 + 1}'


def by_weekday(sale):
    return f'{sale.date.isoweekday()} {sale.date:%a}'


def by_customer(sale):
    return sale.customer


def by_region(sale):
    return sale.region


def by_product(sale):
    return sale.product


GROUPS = {
    'day': by_day,
    'month': by_month,
    'quarter': by_quarter,
    'weekday': by_weekday,
    'customer': by_customer,
    'region': by_region,
    'product': by_product,
}


class Summary:
    """Running totals of one group."""

    __slots__ = ('sales', 'refunds', 'quantity', 'cents')

    def __init__(self):
        self.sales = 0
        self.refunds = 0
        self.quantity = 0
        self.cents = 0

    def add(self, sale):
        if sale.refund:
            self.refunds += 1
        else:
            self.sales += 1
        self.quantity += sale.quantity
        self.cents += sale.total

    def merge(self, other):
        self.sales += other.sales
        self.refunds += other.refunds
        self.quantity += other.quantity
        self.cents += other.cents


def summarise(sales, key):
    """Return {group name: Summary}."""
    groups = {}
    for sale in sales:
        name = key(sale)
        if name not in groups:
            groups[name] = Summary()
        groups[name].add(sale)
    return groups


def grand_total(groups):
    total = Summary()
    for summary in groups.values():
        total.merge(summary)
    return total


def order(groups, sort, limit):
    """Sort by name, or by amount with the largest first."""
    if sort == 'amount':
        names = sorted(groups, key=lambda name: (-groups[name].cents, name))
    else:
        names = sorted(groups)
    return names if limit is None else names[:limit]


# Output


def format_cents(cents):
    sign = '-' if cents < 0 else ''
    whole, fraction = divmod(abs(cents), 100)
    return f'{sign}{whole:,}.{fraction:02d}'


def format_share(cents, total):
    if not total:
        return '-'
    return f'{100 * cents / total:.1f}%'


def table_rows(groups, names):
    total = grand_total(groups)
    for name in names:
        summary = groups[name]
        yield (
            name,
            str(summary.sales),
            str(summary.refunds),
            str(summary.quantity),
            format_cents(summary.cents),
            format_share(summary.cents, total.cents),
        )
    yield (
        'total',
        str(total.sales),
        str(total.refunds),
        str(total.quantity),
        format_cents(total.cents),
        format_share(total.cents, total.cents),
    )


def format_table(heading, rows):
    """Align the first column left and the others right."""
    rows = [(heading, 'sales', 'refunds', 'quantity', 'amount', 'share'), *rows]
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    lines = []
    for row in rows:
        cells = [row[0].ljust(widths[0])]
        cells += [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]
        lines.append('  '.join(cells).rstrip())
    return '\n'.join(lines)


def write_csv(groups, names, heading, output):
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow((heading, 'sales', 'refunds', 'quantity', 'amount'))
    for name in names:
        summary = groups[name]
        amount = format_cents(summary.cents).replace(',', '')
        writer.writerow((name, summary.sales, summary.refunds, summary.quantity, amount))


# Command line


def date_argument(text):
    try:
        return parse_date(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def limit_argument(text):
    limit = int(text)
    if limit < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return limit


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('file', help='CSV file to read, or - for standard input')
    parser.add_argument('--by', choices=sorted(GROUPS), default='month', help='how to group the sales')
    parser.add_argument('--from', dest='first', type=date_argument, help='skip earlier sales')
    parser.add_argument('--to', dest='last', type=date_argument, help='skip later sales')
    parser.add_argument('--no-refunds', action='store_true', help='leave out negative quantities')
    parser.add_argument('--sort', choices=('name', 'amount'), default='name')
    parser.add_argument('--limit', type=limit_argument, help='print only the first groups')
    parser.add_argument('--csv', action='store_true', help='write CSV instead of a table')
    return parser


def load(name):
    if name == '-':
        return list(read_sales(sys.stdin))
    with open(name, encoding='utf-8', newline='') as source:
        return list(read_sales(source))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        sales = load(args.file)
    except (OSError, InputError) as error:
        print(f'report.py: {error}', file=sys.stderr)
        return 1
    sales = between(sales, args.first, args.last)
    if args.no_refunds:
        sales = without_refunds(sales)
    groups = summarise(sales, GROUPS[args.by])
    names = order(groups, args.sort, args.limit)
    if args.csv:
        write_csv(groups, names, args.by, sys.stdout)
    else:
        print(format_table(args.by, table_rows(groups, names)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
