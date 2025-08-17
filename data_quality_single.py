
# data_quality_single.py
# A single-file Dash app to inspect and visualize data quality for a tabular dataset.
# Author: Consolidated by ChatGPT (based on user's Data-Quality-Module goals)
# Run: python data_quality_single.py  -> then open the printed local URL

import io
import base64
from datetime import datetime

import pandas as pd
import numpy as np

from dash import Dash, html, dcc, dash_table, Input, Output, State, no_update
import plotly.graph_objects as go

# -----------------------------
# Helpers
# -----------------------------
def safe_rename_key_column(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize a 'key' column if present under various common names
    for col in df.columns:
        if str(col).strip().lower() in {'column', 'column_name', 'key', 'id'}:
            if col != 'key':
                df = df.rename(columns={col: 'key'})
            break
    return df

def load_dataframe(contents: str, filename: str) -> pd.DataFrame:
    """Decode uploaded file (CSV/Excel/Parquet)."""
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    name = filename.lower()
    if name.endswith('.csv'):
        df = pd.read_csv(io.BytesIO(decoded))
    elif name.endswith('.xlsx') or name.endswith('.xls'):
        df = pd.read_excel(io.BytesIO(decoded))
    elif name.endswith('.parquet'):
        df = pd.read_parquet(io.BytesIO(decoded))
    else:
        # try csv fallback
        df = pd.read_csv(io.BytesIO(decoded))
    return safe_rename_key_column(df)

def profile_dataframe(df: pd.DataFrame) -> dict:
    """Basic dataset-level quality profile."""
    n_rows = len(df)
    n_cols = df.shape[1]
    missing_cells = df.isna().sum().sum()
    total_cells = n_rows * n_cols if n_rows and n_cols else 0
    missing_rate = (missing_cells / total_cells * 100) if total_cells else 0.0
    duplicate_rows = df.duplicated().sum()
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
    return {
        'rows': n_rows,
        'columns': n_cols,
        'missing_cells': int(missing_cells),
        'missing_rate_pct': round(missing_rate, 2),
        'duplicate_rows': int(duplicate_rows),
        'memory_mb': round(memory_mb, 2),
    }

def column_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column quality metrics."""
    records = []
    for col in df.columns:
        s = df[col]
        nonnull = s.notna().sum()
        nulls = s.isna().sum()
        dtype = str(s.dtype)
        unique = s.nunique(dropna=True)
        completeness = (nonnull / len(df) * 100) if len(df) else 0.0
        # simple validity check: for numerics ensure finite; for strings strip empties
        valid = nonnull
        if np.issubdtype(s.dtype, np.number):
            valid = np.isfinite(s).sum()
        elif s.dtype == 'object':
            valid = s.astype(str).str.strip().replace({'': np.nan}).notna().sum()
        validity = (valid / len(df) * 100) if len(df) else 0.0
        records.append({
            'Column': col,
            'Dtype': dtype,
            'Non-Null': int(nonnull),
            'Nulls': int(nulls),
            'Completeness %': round(completeness, 2),
            'Unique': int(unique),
            'Validity %': round(validity, 2),
        })
    return pd.DataFrame(records).sort_values(by=['Completeness %','Validity %','Column'], ascending=[True,True,True])

def missingness_bar(df_cols: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=df_cols['Column'], y=100 - df_cols['Completeness %'], name='Missing %')
    fig.update_layout(
        title='Missing Percentage by Column',
        xaxis_title='Column',
        yaxis_title='Percent',
        bargap=0.2,
        height=420,
        margin=dict(l=40, r=20, t=60, b=80),
    )
    return fig

def dtype_pie(df: pd.DataFrame) -> go.Figure:
    counts = (
        df.dtypes.astype(str)
          .replace({'int64':'int','int32':'int','float64':'float','float32':'float'})
          .value_counts()
          .reset_index()
    )
    counts.columns = ['dtype','count']
    fig = go.Figure(data=[go.Pie(labels=counts['dtype'], values=counts['count'])])
    fig.update_layout(title='Column Data Types', height=380, margin=dict(l=40, r=20, t=60, b=40))
    return fig

# -----------------------------
# App
# -----------------------------
app = Dash(__name__)
app.title = "Data Quality (Single File)"

app.layout = html.Div([
    html.H1("Data Quality Module", style={'marginBottom': 0}),
    html.Div("Upload a CSV/Excel/Parquet file to analyze quality metrics.", style={'color':'#555','marginBottom':'1rem'}),
    dcc.Upload(
        id='uploader', children=html.Div(['Drag & Drop or ', html.A('Select a file')]),
        style={'width':'100%','height':'80px','lineHeight':'80px','borderWidth':'1px','borderStyle':'dashed',
               'borderRadius':'8px','textAlign':'center','margin-bottom':'16px'}
    ),
    html.Div(id='summary-cards', style={'display':'grid','gridTemplateColumns':'repeat(auto-fit, minmax(180px, 1fr))','gap':'12px'}),
    html.Div([
        html.Div([dcc.Graph(id='missing-fig')], style={'flex':'2'}),
        html.Div([dcc.Graph(id='dtype-fig')], style={'flex':'1'}),
    ], style={'display':'flex','gap':'12px','marginTop':'12px','flexWrap':'wrap'}),
    html.H3("Per-Column Quality"),
    dash_table.DataTable(
        id='quality-table',
        columns=[
            {'name':'Column','id':'Column'},
            {'name':'Dtype','id':'Dtype'},
            {'name':'Non-Null','id':'Non-Null','type':'numeric','format':{'locale':{'group':','}}},
            {'name':'Nulls','id':'Nulls','type':'numeric','format':{'locale':{'group':','}}},
            {'name':'Completeness %','id':'Completeness %','type':'numeric'},
            {'name':'Unique','id':'Unique','type':'numeric','format':{'locale':{'group':','}}},
            {'name':'Validity %','id':'Validity %','type':'numeric'},
        ],
        page_size=12,
        sort_action='native',
        filter_action='native',
        style_table={'overflowX':'auto'},
        style_cell={'minWidth':'90px','maxWidth':'320px','whiteSpace':'normal'},
    ),
    html.Div([
        html.Button("Download Column Metrics (CSV)", id="btn-dl-cols"),
        dcc.Download(id="dl-cols"),
    ], style={'marginTop':'12px'}),
    dcc.Store(id='store-df'),
    dcc.Store(id='store-col-metrics'),
    html.Hr(),
    html.Div(["Built ", datetime.now().strftime('%Y-%m-%d %H:%M')])
], style={'maxWidth':'1200px','margin':'0 auto','padding':'18px'})

# -----------------------------
# Callbacks
# -----------------------------
@app.callback(
    Output('store-df','data'),
    Output('summary-cards','children'),
    Input('uploader','contents'),
    State('uploader','filename'),
    prevent_initial_call=True
)
def on_upload(contents, filename):
    if contents is None:
        return no_update, no_update
    try:
        df = load_dataframe(contents, filename)
    except Exception as e:
        return no_update, [html.Div(f"Error reading file: {e}", style={'color':'crimson'})]
    prof = profile_dataframe(df)
    cards = []
    for label, key in [
        ('Rows','rows'),
        ('Columns','columns'),
        ('Missing cells','missing_cells'),
        ('Missing rate %','missing_rate_pct'),
        ('Duplicate rows','duplicate_rows'),
        ('Memory (MB)','memory_mb'),
    ]:
        cards.append(
            html.Div([html.Div(label, style={'fontSize':'12px','color':'#666'}),
                      html.Div(str(prof[key]), style={'fontWeight':'600','fontSize':'18px'})],
                     style={'border':'1px solid #eee','borderRadius':'10px','padding':'12px'})
        )
    return df.to_json(date_format='iso', orient='split'), cards

@app.callback(
    Output('quality-table','data'),
    Output('store-col-metrics','data'),
    Output('missing-fig','figure'),
    Output('dtype-fig','figure'),
    Input('store-df','data'),
    prevent_initial_call=True
)
def update_metrics(df_json):
    if not df_json:
        return [], None, go.Figure(), go.Figure()
    df = pd.read_json(df_json, orient='split')
    col_df = column_quality(df)
    return col_df.to_dict('records'), col_df.to_json(date_format='iso', orient='split'), missingness_bar(col_df), dtype_pie(df)

@app.callback(
    Output('dl-cols','data'),
    Input('btn-dl-cols','n_clicks'),
    State('store-col-metrics','data'),
    prevent_initial_call=True
)
def download_cols(n, col_json):
    if not col_json:
        return no_update
    col_df = pd.read_json(col_json, orient='split')
    return dcc.send_data_frame(col_df.to_csv, filename=f"column_quality_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", index=False)

if __name__ == "__main__":
    app.run(debug=True)
