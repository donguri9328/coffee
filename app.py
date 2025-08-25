from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# データ読み込み
df = pd.read_csv("tonya_coffee_all_products.csv")
features = ["苦味", "酸味", "甘み", "コク", "香り"]


def calculate_recommendation(answers):
    scores = {f: 3 for f in features}
    preference_weight = {f: 0 for f in features}

    # 時間帯
    time = answers.get("time")
    if time == "朝":
        scores["苦味"] += 1
        scores["甘み"] -= 1
        preference_weight["酸味"] += 1
    elif time == "昼":
        scores["甘み"] += 1
        scores["苦味"] += 1
        preference_weight["香り"] += 1
    elif time == "夜":
        scores["苦味"] -= 2
        scores["甘み"] += 1
        scores["コク"] += 1
        preference_weight["甘み"] += 1
        preference_weight["コク"] += 1

    # シーン
    scene = answers.get("scene")
    if scene == "仕事中":
        scores["苦味"] += 1
        scores["コク"] += 1
        preference_weight["苦味"] += 1
    elif scene == "リラックス":
        scores["甘み"] += 1
        scores["香り"] += 2
        preference_weight["香り"] += 2
        preference_weight["甘み"] += 1
    elif scene == "食後":
        scores["コク"] -= 1
        scores["甘み"] += 1
        preference_weight["苦味"] += 2

    # フルーツ
    fruit = answers.get("fruit")
    if fruit == "オレンジ":
        scores["苦味"] += 1
        preference_weight["苦味"] += 1
    elif fruit == "バナナ":
        scores["香り"] += 1
        preference_weight["香り"] += 1
    elif fruit == "いちご":
        scores["コク"] += 1
        preference_weight["苦味"] += 1

    # デザート
    sweets = answers.get("sweets")
    if sweets == "ティラミス":
        scores["コク"] += 1
        scores["甘み"] -= 1
        preference_weight["香り"] += 1
    elif sweets == "レモンタルト":
        scores["酸味"] -= 1
        preference_weight["香り"] += 1
    elif sweets == "ショコラケーキ":
        scores["コク"] += 1
        scores["甘み"] -= 1
        preference_weight["コク"] += 1
    elif sweets == "いちごのショートケーキ":
        scores["甘み"] += 1
        preference_weight["コク"] += 1
    elif sweets == "和菓子":
        scores["酸味"] += 2
        preference_weight["酸味"] += 1

    # 食べ物
    foods = answers.get("foods")
    if foods == "カルボナーラ":
        scores["コク"] += 1
        preference_weight["甘み"] += 1
    elif foods == "寿司":
        scores["酸味"] += 1
        preference_weight["香り"] += 1
    elif foods == "サラダ":
        scores["酸味"] += 1
        preference_weight["苦味"] -= 1
    elif foods == "ステーキ":
        scores["コク"] += 1
        preference_weight["苦味"] += 1

    # スコアを1〜5に制限
    for k in scores:
        scores[k] = max(1, min(5, scores[k]))

    # ユーザーベクトル計算
    user_vector = np.array([scores[f] for f in features])
    weights = np.array([preference_weight[f] for f in features])
    scaled_weights = weights * 0.2
    weighted_user_vector = user_vector * scaled_weights
    weighted_user_vector = weighted_user_vector.reshape(1, -1)

    product_vectors = df[features].values * scaled_weights
    similarity = cosine_similarity(weighted_user_vector, product_vectors).flatten()
    df_copy = df.copy()
    df_copy["similarity"] = similarity

    top1 = df_copy.sort_values(by="similarity", ascending=False).iloc[0]
    top_similar = df_copy.sort_values(by="similarity", ascending=False).iloc[1:4]

    return scores, top1, top_similar


# ルーティング
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/question/time", methods=["GET", "POST"])
def question_time():
    if request.method == "POST":
        time = request.form.get("time")
        return redirect(url_for("question_scene", time=time))
    return render_template("question_time.html")


@app.route("/scene", methods=["GET", "POST"])
def question_scene():
    time = request.args.get("time")
    if request.method == "POST":
        scene = request.form.get("scene")
        return redirect(url_for("question_fruit", time=time, scene=scene))
    return render_template("question_scene.html", time=time)


@app.route("/fruit", methods=["GET", "POST"])
def question_fruit():
    time = request.args.get("time")
    scene = request.args.get("scene")
    if request.method == "POST":
        fruit = request.form.get("fruit")
        return redirect(url_for("question_sweets", time=time, scene=scene, fruit=fruit))
    return render_template("question_fruit.html", time=time, scene=scene)


@app.route("/sweets", methods=["GET", "POST"])
def question_sweets():
    time = request.args.get("time")
    scene = request.args.get("scene")
    fruit = request.args.get("fruit")
    if request.method == "POST":
        sweets = request.form.get("sweets")
        return redirect(
            url_for(
                "question_foods", time=time, scene=scene, fruit=fruit, sweets=sweets
            )
        )
    return render_template("question_sweets.html", time=time, scene=scene, fruit=fruit)


@app.route("/foods", methods=["GET", "POST"])
def question_foods():
    time = request.args.get("time")
    scene = request.args.get("scene")
    fruit = request.args.get("fruit")
    sweets = request.args.get("sweets")
    if request.method == "POST":
        foods = request.form.get("foods")
        answers = {
            "time": time,
            "scene": scene,
            "fruit": fruit,
            "sweets": sweets,
            "foods": foods,
        }
        user_scores, top1, top_similar = calculate_recommendation(answers)
        return render_template(
            "coffee.html", user_scores=user_scores, top1=top1, top_similar=top_similar
        )
    return render_template(
        "question_foods.html", time=time, scene=scene, fruit=fruit, sweets=sweets
    )


if __name__ == "__main__":
    app.run(debug=True)
