use serde_json::json;

fn main() {
    let path = std::env::args().nth(1).expect("usage: render_template <template-file>");
    let template = std::fs::read_to_string(&path).unwrap();

    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_template("chat", &template).unwrap();
    let t = env.get_template("chat").unwrap();
    // Render a simple two-message conversation.
    let ctx = json!({
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "The capital of France is"}
        ],
        "tools": [],
        "add_generation_prompt": true
    });

    match t.render(ctx) {
        Ok(out) => println!("OK:\n{out}"),
        Err(e) => println!("RENDER ERROR: {e}"),
    }
}
