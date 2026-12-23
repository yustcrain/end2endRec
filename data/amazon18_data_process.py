import argparse
import collections
import gzip
import html
import json
import os
import random
import re
import datetime
import torch
from tqdm import tqdm
import numpy as np


def clean_text(text):
    """移除 HTML 标签和多余空白，清理文本"""
    if not text:
        return ""
    # 移除 HTML 标签
    text = re.sub(r'<[^>]+>', '', str(text))
    # 解码 HTML 实体
    text = html.unescape(text)
    # 替换引号
    text = text.replace("&quot;", "\"").replace("&amp;", "&")
    # 移除多余空白
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def check_path(path):
    """目录不存在时创建目录"""
    os.makedirs(path, exist_ok=True)


def write_json_file(data, file_path):
    """将数据写入 JSON 文件"""
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def write_remap_index(index_map, file_path):
    """将索引映射写入文件"""
    with open(file_path, 'w') as f:
        for original, mapped in index_map.items():
            f.write(f"{original}\t{mapped}\n")


# 数据集名称映射
amazon18_dataset2fullname = {
    'Arts': 'Arts_Crafts_and_Sewing',
    'Games': 'Video_Games',
    'Sports': 'Sports_and_Outdoors',
    'Instruments': 'Musical_Instruments',
    'Scientific': 'Scientific'
}


def get_timestamp_start(year, month):
    """获取指定年月月初的时间戳"""
    return int(datetime.datetime(year=year, month=month, day=1, hour=0, minute=0, second=0, microsecond=0).timestamp())


def load_metadata_json2csv_style(category, metadata_file=None):
    """按 json2csv 的处理方式加载物品元数据"""
    if metadata_file is None:
        metadata_file = f'../meta_{category}.json'
    
    metadata = []
    try:
        with open(metadata_file) as f:
            metadata = [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"Metadata file {metadata_file} not found")
        return [], {}, set()
    
    id_title = {}
    remove_items = set()
    
    for meta in tqdm(metadata, desc="Processing metadata"):
        if ('title' not in meta) or (meta['title'].find('<span id') > -1):
            remove_items.add(meta['asin'])
            continue
        
        # 按 json2csv 的方式清理标题
        meta['title'] = meta["title"].replace("&quot;", "\"").replace("&amp;", "&").strip(" ").strip("\"")
        
        if len(meta['title']) > 1 and len(meta['title'].split(" ")) <= 20:
            id_title[meta['asin']] = meta['title']
            # 保存完整的物品元数据供后续使用
        else:
            remove_items.add(meta['asin'])
    
    return metadata, id_title, remove_items


def load_reviews_json2csv_style(category, reviews_file=None, start_timestamp=None, end_timestamp=None):
    """按 json2csv 的处理方式加载评论"""
    if reviews_file is None:
        try:
            with open(f'../{category}_5.json') as f:
                reviews = [json.loads(line) for line in f]
        except FileNotFoundError:
            try:
                with open(f'../{category}.json') as f:
                    reviews = [json.loads(line) for line in f]
            except FileNotFoundError:
                print(f"Reviews file not found for category {category}")
                return []
    else:
        try:
            with open(reviews_file) as f:
                reviews = [json.loads(line) for line in f]
        except FileNotFoundError:
            print(f"Reviews file {reviews_file} not found")
            return []
    
    # 注意，参照 json2csv，在 k-core 过滤中统一按时间戳过滤
    return reviews


def k_core_filtering_json2csv_style(reviews, id_title, K=5, start_timestamp=None, end_timestamp=None):
    """按 json2csv 的逻辑执行 k-core 过滤"""
    remove_users = set()
    remove_items = set()
    
    # 参照 json2csv 移除没有标题的物品
    for review in reviews:
        if review['asin'] not in id_title:
            remove_items.add(review['asin'])
    
    # 采用与 json2csv 相同的迭代 k-core 过滤逻辑
    while True:
        new_reviews = []
        flag = False
        total = 0
        user_counts = dict()
        item_counts = dict()
        
        for review in tqdm(reviews, desc="K-core filtering"):
            # 与 json2csv 一样，在循环内部按时间戳过滤
            if start_timestamp and end_timestamp:
                if int(review["unixReviewTime"]) < start_timestamp or int(review["unixReviewTime"]) > end_timestamp:
                    continue
            
            if review['reviewerID'] in remove_users or review['asin'] in remove_items:
                continue
            
            if review['reviewerID'] not in user_counts:
                user_counts[review['reviewerID']] = 0
            user_counts[review['reviewerID']] += 1
            
            if review['asin'] not in item_counts:
                item_counts[review['asin']] = 0
            item_counts[review['asin']] += 1
            
            total += 1
            new_reviews.append(review)
        
        # 标记低于阈值的用户和物品，稍后移除
        for user in user_counts:
            if user_counts[user] < K:
                remove_users.add(user)
                flag = True
        
        for item in item_counts:
            if item_counts[item] < K:
                remove_items.add(item)
                flag = True
        
        print(f"Users: {len(user_counts)}, Items: {len(item_counts)}, Reviews: {total}, Density: {total / (len(user_counts) * len(item_counts)) if len(user_counts) > 0 and len(item_counts) > 0 else 0}")
        
        if not flag:
            break
        
        reviews = new_reviews
    
    return new_reviews, user_counts, item_counts


def convert_inters2dict_amazon18_style(reviews):
    """将交互记录转换为 amazon18_data_process 使用的字典格式"""
    user2items = collections.defaultdict(list)
    user2index, item2index = dict(), dict()
    
    # 按用户分别对评论进行时间排序
    user_reviews = collections.defaultdict(list)
    for review in reviews:
        user_reviews[review['reviewerID']].append(review)
    
    # 按时间戳排序每个用户的评论，沿用 json2csv 的做法保留重复记录
    for user in user_reviews:
        user_reviews[user].sort(key=lambda x: int(x['unixReviewTime']))
    
    # 创建映射和交互记录
    interactions = []
    for user in user_reviews:
        if user not in user2index:
            user2index[user] = len(user2index)
        
        user_items = []
        for review in user_reviews[user]:
            item = review['asin']
            if item not in item2index:
                item2index[item] = len(item2index)
            
            user_items.append(item)
            interactions.append((
                user, item, 
                float(review['overall']), 
                int(review['unixReviewTime'])
            ))
        
        user2items[user2index[user]] = [item2index[item] for item in user_items]
    
    return user2items, user2index, item2index, interactions


def generate_interaction_list_json2csv_style(reviews, user2index, item2index, id_title):
    """参照 json2csv 生成交互列表，以便按 8∶1∶1 划分数据"""
    # 参照 json2csv 生成用户交互记录
    interact = dict()
    item2id = {item: idx for item, idx in item2index.items()}
    
    for review in tqdm(reviews, desc="Building interaction list"):
        user = review['reviewerID']
        item = review['asin']
        
        if user not in interact:
            interact[user] = {
                'items': [],
                'ratings': [],
                'timestamps': [],
                'item_ids': [],
                'titles': []
            }
        
        # 与 json2csv 一样，保留全部交互记录（不做去重）
        interact[user]['items'].append(item)
        interact[user]['ratings'].append(review['overall'])
        interact[user]['timestamps'].append(review['unixReviewTime'])
        interact[user]['item_ids'].append(item2id[item])
        interact[user]['titles'].append(id_title[item])
    
    # 按用户分别对交互记录进行时间排序
    interaction_list = []
    for user in tqdm(interact.keys(), desc="Creating interaction sequences"):
        items = interact[user]['items']
        ratings = interact[user]['ratings']
        timestamps = interact[user]['timestamps']
        item_ids = interact[user]['item_ids']
        titles = interact[user]['titles']
        
        # 将所有交互记录按时间戳排序
        all_data = list(zip(items, ratings, timestamps, item_ids, titles))
        all_data.sort(key=lambda x: int(x[2]))
        items, ratings, timestamps, item_ids, titles = zip(*all_data)
        items, ratings, timestamps, item_ids, titles = list(items), list(ratings), list(timestamps), list(item_ids), list(titles)
        
        # 参照 json2csv 生成序列，采用滑动窗口，历史长度最多为 10
        for i in range(1, len(items)):
            st = max(i - 10, 0)
            interaction_list.append([
                user,                    # 用户 ID（user_id）
                items[st:i],            # 历史物品的 ASIN（item_asins）
                items[i],               # 目标物品的 ASIN（item_asin）
                item_ids[st:i],         # 历史物品 ID（history_item_id）
                item_ids[i],            # 目标物品 ID（item_id）
                titles[st:i],           # 历史物品标题（history_item_title）
                titles[i],              # 目标物品标题（item_title）
                ratings[st:i],          # 历史评分（history_rating）
                ratings[i],             # 目标物品评分（rating）
                timestamps[st:i],       # 历史交互时间戳（history_timestamp）
                timestamps[i]           # 目标交互时间戳（timestamp）
            ])
    
    # 按时间戳排序，以便按时间顺序划分数据
    interaction_list.sort(key=lambda x: int(x[-1]))
    return interaction_list


def convert_to_atomic_files_json2csv_style(args, interaction_list, user2index):
    """参照 json2csv 将交互列表按 8∶1∶1 写入训练、验证和测试文件"""
    print('Convert dataset: ')
    print(' Dataset: ', args.dataset)
    
    # 创建输出目录
    check_path(os.path.join(args.output_path, args.dataset))
    
    # 参照 json2csv 按 8∶1∶1 划分数据
    total_len = len(interaction_list)
    train_end = int(total_len * 0.8)
    valid_end = int(total_len * 0.9)
    
    train_interactions = interaction_list[:train_end]
    valid_interactions = interaction_list[train_end:valid_end]
    test_interactions = interaction_list[valid_end:]
    
    print(f"Train interactions: {len(train_interactions)}")
    print(f"Valid interactions: {len(valid_interactions)}")
    print(f"Test interactions: {len(test_interactions)}")
    
    # 写入训练集文件
    with open(os.path.join(args.output_path, args.dataset, f'{args.dataset}.train.inter'), 'w') as file:
        file.write('user_id:token\titem_id_list:token_seq\titem_id:token\n')
        for interaction in train_interactions:
            user_id_original = interaction[0]
            user_id = user2index[user_id_original]  
            history_item_ids = [str(x) for x in interaction[3]]  # 历史物品 ID
            target_item_id = str(interaction[4])  # 目标物品 ID
            
            # 参照 amazon18，仅保留最近 50 个历史物品
            history_seq = history_item_ids[-50:]
            file.write(f'{user_id}\t{" ".join(history_seq)}\t{target_item_id}\n')
    
    # 写入验证集文件
    with open(os.path.join(args.output_path, args.dataset, f'{args.dataset}.valid.inter'), 'w') as file:
        file.write('user_id:token\titem_id_list:token_seq\titem_id:token\n')
        for interaction in valid_interactions:
            user_id_original = interaction[0]
            user_id = user2index[user_id_original]  
            history_item_ids = [str(x) for x in interaction[3]]  # 历史物品 ID
            target_item_id = str(interaction[4])  # 目标物品 ID
            
            # 参照 amazon18，仅保留最近 50 个历史物品
            history_seq = history_item_ids[-50:]
            file.write(f'{user_id}\t{" ".join(history_seq)}\t{target_item_id}\n')
    
    # 写入测试集文件
    with open(os.path.join(args.output_path, args.dataset, f'{args.dataset}.test.inter'), 'w') as file:
        file.write('user_id:token\titem_id_list:token_seq\titem_id:token\n')
        for interaction in test_interactions:
            user_id_original = interaction[0]
            user_id = user2index[user_id_original] 
            history_item_ids = [str(x) for x in interaction[3]]  # 历史物品 ID
            target_item_id = str(interaction[4])  # 目标物品 ID
            
            # 参照 amazon18，仅保留最近 50 个历史物品
            history_seq = history_item_ids[-50:]
            file.write(f'{user_id}\t{" ".join(history_seq)}\t{target_item_id}\n')
    
    return train_interactions, valid_interactions, test_interactions


def load_review_data_amazon18_style(reviews, user2index, item2index):
    """参照 amazon18_data_process 加载评论数据"""
    review_data = {}
    
    for review in tqdm(reviews, desc='Load reviews'):
        try:
            user = review['reviewerID']
            item = review['asin']
            
            if user in user2index and item in item2index:
                uid = user2index[user]
                iid = item2index[item]
                
                # 使用时间戳区分同一用户在不同时间与同一物品的交互
                timestamp = review['unixReviewTime']
                unique_key = str((uid, iid, timestamp))
                
            else:
                continue
                
            if 'reviewText' in review:
                review_text = clean_text(review['reviewText'])
            else:
                review_text = ''
                
            if 'summary' in review:
                summary = clean_text(review['summary'])
            else:
                summary = ''
                
            review_data[unique_key] = {"review": review_text, "summary": summary}
            
        except (ValueError, KeyError):
            continue
    
    return review_data


def create_item_features_amazon18_style(metadata, item2index, id_title):
    """参照 amazon18_data_process 生成物品特征"""
    item2feature = collections.defaultdict(dict)
    
    # 构建 ASIN 到物品元数据的映射
    asin_to_meta = {}
    for meta in metadata:
        asin_to_meta[meta['asin']] = meta
    
    for item_asin, item_id in item2index.items():
        if item_asin in asin_to_meta:
            meta = asin_to_meta[item_asin]
            
            title = id_title.get(item_asin, clean_text(meta.get("title", "")))
            
            descriptions = meta.get("description", "")
            if descriptions:
                descriptions = clean_text(descriptions)
            else:
                descriptions = ""
                
            brand = meta.get("brand", "").replace("by\n", "").strip()
            
            categories = meta.get("categories", [])
            if categories and len(categories) > 0:
                # 同时处理列表和字符串格式
                if isinstance(categories[0], list):
                    # 展平嵌套的类别列表
                    flat_categories = []
                    for cat_group in categories:
                        flat_categories.extend(cat_group)
                    categories = flat_categories
                
                # 过滤无效类别
                new_categories = []
                for category in categories:
                    if "</span>" not in str(category):
                        new_categories.append(str(category).strip())
                categories = ",".join(new_categories).strip()
            else:
                categories = ""
            
            item2feature[item_id] = {
                "title": title,
                "description": descriptions,
                "brand": brand,
                "categories": categories
            }
    
    return item2feature


def process_dataset_recursive(args, metadata, reviews, start_timestamp, end_timestamp):
    """参照 json2csv，递归调整年份以处理数据集"""
    
    # 加载物品元数据
    metadata, id_title, remove_items = load_metadata_json2csv_style(
        args.dataset, args.metadata_file
    )
    
    if not metadata:
        print(f"Error: No metadata found for dataset {args.dataset}")
        return None
    
    print(f"Loaded {len(metadata)} metadata items, {len(id_title)} with valid titles")
    
    # 在 k-core 迭代过滤期间按时间戳过滤
    print("Performing k-core filtering...")
    filtered_reviews, user_counts, item_counts = k_core_filtering_json2csv_style(
        reviews, id_title, args.user_k, start_timestamp, end_timestamp
    )
    
    print(f"After filtering: {len(user_counts)} users, {len(item_counts)} items, {len(filtered_reviews)} reviews")
    
    # 参照 json2csv 检查是否需要扩大时间范围
    if args.st_year > 1996 and len(item_counts) < 3000:
        print(f"Items count {len(item_counts)} < 3000, expanding time range...")
        args.st_year -= 1
        new_start_timestamp = get_timestamp_start(args.st_year, args.st_month)
        print(f"New time range: {args.st_year}-{args.st_month} to {args.ed_year}-{args.ed_month}")
        return process_dataset_recursive(args, metadata, reviews, new_start_timestamp, end_timestamp)
    
    return filtered_reviews, user_counts, item_counts, metadata, id_title


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Arts', help='Instruments / Arts / Games / Sports')
    parser.add_argument('--user_k', type=int, default=5, help='user k-core filtering')
    parser.add_argument('--item_k', type=int, default=5, help='item k-core filtering')
    parser.add_argument('--st_year', type=int, default=1996, help='start year')
    parser.add_argument('--st_month', type=int, default=10, help='start month')
    parser.add_argument('--ed_year', type=int, default=2018, help='end year')
    parser.add_argument('--ed_month', type=int, default=11, help='end month')
    parser.add_argument('--metadata_file', type=str, default=None, help='metadata file path')
    parser.add_argument('--reviews_file', type=str, default=None, help='reviews file path')
    parser.add_argument('--output_path', type=str, default='./data', help='output directory')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    print(f'Processing dataset: {args.dataset}')
    print(f'Initial time range: {args.st_year}-{args.st_month} to {args.ed_year}-{args.ed_month}')
    print(f'K-core threshold: {args.user_k}')
    
    # 设置时间范围
    start_timestamp = get_timestamp_start(args.st_year, args.st_month)
    end_timestamp = get_timestamp_start(args.ed_year, args.ed_month)
    
    # 先加载评论，暂不按时间戳过滤
    print("Loading reviews...")
    reviews = load_reviews_json2csv_style(
        args.dataset, args.reviews_file
    )
    
    if not reviews:
        print(f"Error: No reviews found for dataset {args.dataset}")
        print("Please check if the reviews file exists and try again.")
        exit(1)
        
    print(f"Loaded {len(reviews)} total reviews")
    
    # 使用递归逻辑处理数据集
    result = process_dataset_recursive(args, None, reviews, start_timestamp, end_timestamp)
    
    if result is None:
        print("Failed to process dataset")
        exit(1)
    
    filtered_reviews, user_counts, item_counts, metadata, id_title = result
    
    print(f"Final filtering results:")
    print(f"Users: {len(user_counts)}, Items: {len(item_counts)}, Reviews: {len(filtered_reviews)}")
    print(f"Density: {len(filtered_reviews) / (len(user_counts) * len(item_counts)) if len(user_counts) > 0 and len(item_counts) > 0 else 0}")
    
    # 转换为 amazon18 格式
    print("Converting to amazon18 format...")
    user2items, user2index, item2index, interactions = convert_inters2dict_amazon18_style(filtered_reviews)
    
    print(f"After amazon18 conversion:")
    print(f"  User2index: {len(user2index)} users")
    print(f"  Item2index: {len(item2index)} items") 
    print(f"  Interactions: {len(interactions)} interactions")
    
    # 参照 json2csv 生成交互列表，以便按 8∶1∶1 划分
    print("Generating interaction list for 8:1:1 split...")
    interaction_list = generate_interaction_list_json2csv_style(
        filtered_reviews, user2index, item2index, id_title
    )
    
    print(f"Generated {len(interaction_list)} interaction sequences")
    
    # 创建输出目录并划分数据
    train_interactions, valid_interactions, test_interactions = convert_to_atomic_files_json2csv_style(
        args, interaction_list, user2index
    )
    
    # 生成 user2items 映射以兼容 amazon18 格式
    user2items_final = collections.defaultdict(list)
    for user_idx, item_list in user2items.items():
        user2items_final[user_idx] = item_list
    
    # 按 amazon18 格式写入交互文件
    write_json_file(user2items_final, os.path.join(args.output_path, args.dataset, f'{args.dataset}.inter.json'))
    
    # 生成物品特征
    print("Creating item features...")
    item2feature = create_item_features_amazon18_style(metadata, item2index, id_title)
    
    # 加载评论数据
    print("Loading review data...")
    review_data = load_review_data_amazon18_style(filtered_reviews, user2index, item2index)
    
    print(f"Final statistics:")
    print(f"Users: {len(user2index)}")
    print(f"Items: {len(item2index)}")
    print(f"Reviews: {len(review_data)}")
    print(f"Total interaction sequences: {len(interaction_list)}")
    print(f"Train sequences: {len(train_interactions)}")
    print(f"Valid sequences: {len(valid_interactions)}")
    print(f"Test sequences: {len(test_interactions)}")
    
    # 按 amazon18 格式写入输出文件
    write_json_file(item2feature, os.path.join(args.output_path, args.dataset, f'{args.dataset}.item.json'))
    write_json_file(review_data, os.path.join(args.output_path, args.dataset, f'{args.dataset}.review.json'))
    
    write_remap_index(user2index, os.path.join(args.output_path, args.dataset, f'{args.dataset}.user2id'))
    write_remap_index(item2index, os.path.join(args.output_path, args.dataset, f'{args.dataset}.item2id'))
    
    print("Processing completed!")
