use tezllm_gguf::GgufFile;

fn main() {
    let path = std::env::args().nth(1).expect("usage: dump_template <model.gguf>");
    let f = GgufFile::open(&[path.as_str()]).unwrap();
    match f.meta_str("tokenizer.chat_template") {
        Some(t) => println!("{t}"),
        None => println!("(no tokenizer.chat_template)"),
    }
}