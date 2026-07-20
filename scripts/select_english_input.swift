import Carbon

func selectInputSource() -> Bool {
    let targets = ["com.apple.keylayout.ABC", "com.apple.keylayout.US"]
    
    for targetID in targets {
        let filter = [kTISPropertyInputSourceID as String: targetID] as CFDictionary
        if let inputSources = TISCreateInputSourceList(filter, false)?.takeRetainedValue() as? [TISInputSource],
           let source = inputSources.first {
            let status = TISSelectInputSource(source)
            if status == noErr {
                print("Successfully switched input source to \(targetID)")
                return true
            }
        }
    }
    
    // Fallback: search for any ASCII capable keyboard layout
    let filter = [kTISPropertyInputSourceType as String: kTISTypeKeyboardLayout] as CFDictionary
    if let inputSources = TISCreateInputSourceList(filter, false)?.takeRetainedValue() as? [TISInputSource] {
        for source in inputSources {
            guard let ptrID = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) else { continue }
            let id = Unmanaged<AnyObject>.fromOpaque(ptrID).takeUnretainedValue() as! String
            
            guard let ptrAscii = TISGetInputSourceProperty(source, kTISPropertyInputSourceIsASCIICapable) else { continue }
            let isAscii = Unmanaged<AnyObject>.fromOpaque(ptrAscii).takeUnretainedValue() as! Bool
            
            if isAscii {
                let status = TISSelectInputSource(source)
                if status == noErr {
                    print("Found ASCII capable input source: \(id). Switched successfully.")
                    return true
                }
            }
        }
    }
    
    print("Could not find any ASCII capable input source to select.")
    return false
}

_ = selectInputSource()
