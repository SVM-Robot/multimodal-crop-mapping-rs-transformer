import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import shutil
from IPython.display import display
import dataframe_image as dfi 

def plot_conf_matrix(conf_matrix, title="Confusion Matrix", cmap="Blues", figsize=(10, 8), dpi=300, save_png=None, display_matrix=False):


    df = pd.read_csv(conf_matrix, index_col=0)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor="white")
    sns.heatmap(df, ax=ax, annot=True, fmt=".2f", cmap=cmap, cbar_kws={'label': 'Proportion'}, square=True, linewidths=0.5, linecolor="white")
    title = None
    if title is not None:
        ax.set_title(title, pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()

    if save_png:
        fig.savefig(save_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    if display_matrix:
        plt.show()



def _dfi_export(styled_table, save_png):
    import dataframe_image as dfi
    candidates = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "chromium.exe"]
    chrome_path = next((shutil.which(p) for p in candidates if shutil.which(p)), None)
    if chrome_path:
        dfi.export(styled_table, save_png, table_conversion="chrome", chrome_path=chrome_path)
    else:
        # fallback
        dfi.export(styled_table, save_png, table_conversion="matplotlib")

def plot_classification_report(report, title="Classification Report", classes=16, crop_names_csv=None, save_png=None, display_report=False):


    crop_names = crop_names_csv
    # Load crop names mapping
    crop_names_df = pd.read_csv(crop_names)
    crop_name_mapping = dict(zip(crop_names_df['id'], crop_names_df['name']))
    report_dict = pd.read_csv(report).to_dict(orient='list')
    # rename first column to 'Class' but keep it as the first column
    report_dict['Class'] = report_dict.pop('Unnamed: 0')
    if crop_name_mapping is not None:
        # Replace Class_X with actual crop names
        for i, class_name in enumerate(report_dict['Class']):
            if class_name.startswith('Class_'):
                class_id = int(class_name.split('_')[1])
                if class_id in crop_name_mapping:
                    report_dict['Class'][i] = str(class_id) + " - " + crop_name_mapping[class_id]

    # reorder columns to have 'Class' as the first column
    report_dict = {k: report_dict[k] for k in ['Class'] + [col for col in report_dict if col != 'Class']}


    # Convert to DataFrame
    report_df = pd.DataFrame(report_dict)
    # For 'accuracy', 'macro avg', 'weighted avg', support is not meaningful, so set to empty string
    #report_df.loc[8:, "support"] = ""

    # set support to int
    report_df["support"] = report_df["support"].astype(int)
    numeric_cols = ['precision', 'recall', 'f1-score', 'support']

    # Display the table
    #report_df

    # Round to 2 decimals for numeric columns
    report_df_rounded = report_df.copy()
    for col in ['precision', 'recall', 'f1-score']:
        report_df_rounded[col] = report_df_rounded[col].apply(lambda x: f"{x:.2f}" if isinstance(x, float) else x)

    # Insert multiple empty rows after class 8 (row index 7) for more spacing
    empty_row = pd.Series({col: "" for col in report_df_rounded.columns})
    empty_rows = pd.DataFrame([empty_row] * 1)
    report_df_rounded = pd.concat([
        report_df_rounded.iloc[:classes],
        empty_rows,
        report_df_rounded.iloc[classes:]
    ], ignore_index=True)


    # Create a custom style that makes empty rows match the class rows
    def style_empty_rows(x):
        # Apply same background as class rows (no background color) to empty rows
        return ['' for val in x]

    # Insert multiple empty rows after class 8 (row index 7) for more spacing
    empty_row = pd.Series({col: "" for col in report_df_rounded.columns})
    empty_rows = pd.DataFrame([empty_row] * 0)
    report_df_rounded = pd.concat([
        report_df_rounded.iloc[:classes],
        empty_rows,
        report_df_rounded.iloc[classes:]
    ], ignore_index=True)


    #styled_table = report_df_rounded.style.hide(axis="index").apply(style_empty_rows, axis=1)
    
    styled_table = report_df_rounded.style.hide(axis="index").set_properties(subset=['Class'], **{'text-align': 'left'})


    styled_table = (
        report_df_rounded
        .style
        .hide(axis="index")
        .set_table_styles([
            {'selector': 'th', 'props': [('text-align', 'center')]},
            {'selector': 'td', 'props': [('vertical-align', 'middle')]},
        ])
        .set_properties(subset=['Class'], **{'text-align': 'left'})
        .set_properties(subset=numeric_cols, **{'text-align': 'right'})
    )
    
    styled_table = (
        report_df_rounded
        .style
        .hide(axis="index")
        .set_table_styles([
            # Center all headers by default
            {'selector': 'th.col_heading', 'props': [('text-align', 'center')]},
            # Left-align the first header (Class)
            {'selector': 'th.col_heading.level0.col0', 'props': [('text-align', 'left !important')]},
            # Left-align all cells in first column
            {'selector': 'td.col0', 'props': [('text-align', 'left !important')]},
            # Keep numeric body cells vertically centered
            {'selector': 'td', 'props': [('vertical-align', 'middle')]},
        ], overwrite=False)
        # Redundant but harmless: also enforce via subset mapping
        .set_properties(subset=['Class'], **{'text-align': 'left'})
        .set_properties(subset=numeric_cols, **{'text-align': 'right'})
    )

    if save_png:
        # Export the styled DataFrame as a PNG for slides
        #dfi.export(styled_table, save_png, table_conversion="matplotlib")
        _dfi_export(styled_table, save_png)


    if display_report:
        display(styled_table)
