



fn check_age(age: u8) -> bool {
    age >= 18
}

fn main() {
    let age = 20;
    if check_age(age) {
        println!("You are an adult");
    } else {
        println!("You are not an adult");
    }
}