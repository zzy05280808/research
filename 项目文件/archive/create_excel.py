import pandas as pd

# Data from user input
data = [
    {
        '专业': 'Software Engineering',
        'GPA': '3.58',
        '申请情况': '投了一堆',
        '录取情况': 'CUHK AI4S 录取',
        '备注': ''
    },
    {
        '专业': 'Software Engineering',
        'GPA': '3.55',
        '申请情况': '投了一堆',
        '录取情况': 'NTU AAI 录取',
        '备注': ''
    },
    {
        '专业': 'Physics',
        'GPA': '3.8+ (将近3.9)',
        '申请情况': '未知',
        '录取情况': 'NTU EE 录取，PSI 有可能录取',
        '备注': ''
    },
    {
        '专业': 'Software Engineering',
        'GPA': '3.38',
        '申请情况': '未知',
        '录取情况': '无offer',
        '备注': '港理元宇宙 被拒'
    },
    {
        '专业': '未知',
        'GPA': '3.4+',
        '申请情况': '未知',
        '录取情况': '无offer',
        '备注': '港新 无offer'
    },
    {
        '专业': 'Electrical and Electronic Engineering',
        'GPA': '3.3',
        '申请情况': '未知',
        '录取情况': '无offer',
        '备注': ''
    }
]

# Create DataFrame
df = pd.DataFrame(data)

# Save to Excel
df.to_excel('研究生申请情况.xlsx', index=False, engine='openpyxl')

print("Excel file '研究生申请情况.xlsx' has been created successfully!")