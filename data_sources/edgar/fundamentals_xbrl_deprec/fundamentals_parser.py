import xml.etree.ElementTree as ET
from collections import defaultdict
import pandas as pd


class XBRLParser:
    def __init__(self, data_xml_path: str):
        self.data_path = data_xml_path

        # Standard baseline schemas
        self.ns = {
            'link': 'http://www.xbrl.org/2003/linkbase',
            'xlink': 'http://www.w3.org/1999/xlink',
            'us-gaap': 'http://fasb.org/us-gaap/2025',
            'dei': 'http://xbrl.sec.gov/dei/2025',
            'xbrli': 'http://www.xbrl.org/2003/instance'
        }

    def clean_tag(self, href_or_label: str) -> str:
        """
        UNIVERSAL CLEANER: Extracts the pure element core name.
        Handles both schema hashes (#us-gaap_Assets) and locator patterns (loc_Assets).
        e.g. aapl_IPhoneMember -> IPhoneMember
        """
        if '#' in href_or_label:
            raw_target = href_or_label.split('#')[-1]
        elif 'loc_' in href_or_label:
            raw_target = href_or_label.replace('loc_', '')
        else:
            raw_target = href_or_label

        # Core Fix: Strip company text prefixes divided by underscores (e.g., aapl_IPhoneMember -> IPhoneMember)
        if '_' in raw_target:
            parts = raw_target.split('_')
            # If it starts with a known framework type or short ticker identifier, skip it
            if len(parts) > 1 and (
                    len(parts[0]) <= 5 or parts[0] in ['us-gaap', 'dei', 'srt',
                                                       'crt']):
                return "_".join(parts[1:])
        return raw_target

    def parse_contexts(self, root) -> dict:
        """
        Parses contexts dynamically independent of XML namespace variations.
        e.g. geography for iPhone sales
        """
        contexts = {}
        for ctx in root.findall(
                './/{http://www.xbrl.org/2003/instance}context'):
            ctx_id = ctx.get('id')
            period = ctx.find('{http://www.xbrl.org/2003/instance}period')

            dimensions_dict = {}
            segment = ctx.find('.//{http://www.xbrl.org/2003/instance}segment')

            if segment is not None:
                for child in segment:
                    if 'explicitMember' in child.tag:
                        axis_attr = child.get('dimension')
                        if axis_attr and child.text:
                            # Normalize namespaces using the same trailing split logic
                            axis_clean = axis_attr.split(':')[-1]
                            member_clean = child.text.split(':')[-1]
                            dimensions_dict[axis_clean] = member_clean

            segment_string = "_".join(
                dimensions_dict.values()) if dimensions_dict else None

            if period is not None:
                instant = period.find(
                    '{http://www.xbrl.org/2003/instance}instant')
                if instant is not None:
                    contexts[ctx_id] = {
                        'type': 'instant',
                        'start_date': instant.text,
                        'end_date': instant.text,
                        'segment_str': segment_string,
                        'dimensions': dimensions_dict
                    }
                else:
                    start = period.find(
                        '{http://www.xbrl.org/2003/instance}start_date')
                    if start is None: start = period.find(
                        '{http://www.xbrl.org/2003/instance}startDate')
                    end = period.find(
                        '{http://www.xbrl.org/2003/instance}end_date')
                    if end is None: end = period.find(
                        '{http://www.xbrl.org/2003/instance}endDate')

                    if start is not None and end is not None:
                        contexts[ctx_id] = {
                            'type': 'duration',
                            'start_date': start.text,
                            'end_date': end.text,
                            'segment_str': segment_string,
                            'dimensions': dimensions_dict
                        }
        return contexts

    def parse_financial_facts_df(self) -> pd.DataFrame:
        """Parses financial facts and returns a clean grid with perfectly translated labels."""
        tree = ET.parse(self.data_path)
        root = tree.getroot()

        contexts = self.parse_contexts(root)

        records = []

        for elem in root:
            if elem.text and elem.get('contextRef'):
                if '}' in elem.tag:
                    namespace_url, tag_clean = elem.tag.split('}')
                    if 'us-gaap' in namespace_url:
                        ns_prefix = 'us-gaap'
                    elif 'dei' in namespace_url:
                        ns_prefix = 'dei'
                    elif 'srt' in namespace_url:
                        ns_prefix = 'srt'
                    else:
                        url_clean = namespace_url.replace('http://',
                                                          '').replace(
                            'https://', '')
                        domain = url_clean.split('/')[0]
                        ns_prefix = domain.split('.')[-2] if len(
                            domain.split('.')) >= 2 else domain
                else:
                    tag_clean = elem.tag
                    ns_prefix = 'unknown'

                ctx_id = elem.get('contextRef')
                ctx_info = contexts.get(ctx_id, {
                    'type': 'unknown', 'start_date': None, 'end_date': None,
                    'segment_str': None, 'dimensions': {}
                })

                if elem.get('unitRef') is not None:
                    try:
                        val = int(elem.text)
                        base_concept = tag_clean
                        final_concept = f"{tag_clean}_{ctx_info['segment_str']}" if ctx_info.get(
                            'segment_str') else tag_clean

                        base_row = {
                            'accounting_standard': ns_prefix,
                            'base_concept': base_concept,
                            'concept_signature': final_concept,
                            'value': val,
                            'type': ctx_info['type'],
                            'start_date': ctx_info['start_date'],
                            'end_date': ctx_info['end_date'],
                            'context_id': ctx_id
                        }

                        if not ctx_info['dimensions']:
                            base_row.update({'axis': None, 'member': None})
                            records.append(base_row)
                        else:
                            for axis, member in ctx_info['dimensions'].items():
                                row_copy = base_row.copy()
                                row_copy.update({
                                    'axis': axis,
                                    'member': member,
                                })
                                records.append(row_copy)
                    except ValueError:
                        continue

        df = pd.DataFrame(records)
        return df


# --- Execution Execution ---
if __name__ == "__main__":
    data_file = "aapl-20250927_htm.xml"

    parser = XBRLParser(data_file)
    df_facts = parser.parse_financial_facts_df()

    print("--- Checking Translated Member Labels ---")
    iphone_check = df_facts[df_facts['member'] == 'IPhoneMember']

    # from gemini.gemini_api import GeminiAPI
    #
    # test = GeminiAPI().prompt(f"You are a financial parser for financial statements"
    #                           f"for SEC filings. Parse {df_facts.head(5).to_json()} into standardised"
    #                           f"line items.", False)
